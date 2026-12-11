using System;
using System.Collections;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

namespace ASLGuideAttempt
{
    /// <summary>Unity Editor test scene: Windows webcam -> Python MediaPipe -> Unity classifier.</summary>
    public sealed class ASLDesktopWebcamDemo : MonoBehaviour
    {
        private const int ModelSize = 256;
        private const int PythonPort = 39541;
        private const float InferenceInterval = 0.28f;

        private WebCamTexture cameraTexture;
        private Texture2D previewTexture;
        private Texture2D modelTexture;
        private Texture2D whitePixel;
        private Color32[] cameraPixels;
        private Color32[] previewPixels;
        private Color32[] modelPixels;
        private WebCamDevice[] devices = new WebCamDevice[0];
        private int selectedDevice;
        private int previewWidth;
        private int previewHeight;
        private float nextInferenceTime;
        private uint sequence;
        private uint lastAppliedSequence;
        private bool bridgeHasResponded;
        private float[] features;
        private string prediction = "—";
        private float confidence;
        private string status = "Starting desktop webcam test…";
        private ASLForestModel classifier;
        private ASLWordBoardGame wordBoard;
        private GUIStyle headingStyle;
        private GUIStyle statusStyle;
        private GUIStyle predictionStyle;

#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
        private UdpClient receiveSocket;
        private UdpClient sendSocket;
        private Thread receiveThread;
        private volatile bool receiveRunning;
        private readonly object resultLock = new object();
        private float[] pendingFeatures;
        private uint pendingSequence;
        private bool pendingHand;
        private Process bridgeProcess;
#endif

        private void Start()
        {
            Application.runInBackground = true;
            // Unity uses the converted tree binary for classification; Python is only
            // the desktop MediaPipe feature-extraction helper.
            StartCoroutine(ASLForestModel.Load("asl_landmark_forest.bin", OnModelLoaded));
            whitePixel = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            whitePixel.SetPixel(0, 0, Color.white);
            whitePixel.Apply(false, true);
            wordBoard = GetComponent<ASLWordBoardGame>();
            if (wordBoard == null) wordBoard = gameObject.AddComponent<ASLWordBoardGame>();
#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
            RefreshCameras();
            StartPythonBridge();
#else
            status = "This scene's live landmark bridge runs in the Windows Unity Editor.";
#endif
        }

        private void OnModelLoaded(ASLForestModel model, string error)
        {
            classifier = model;
            if (model == null) status = error;
        }

#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
        private void RefreshCameras()
        {
            devices = WebCamTexture.devices;
            if (devices.Length == 0)
            {
                StopCamera();
                status = "No Windows webcam found. Start DroidCam PC Client and enable DroidCam Video, then refresh.";
                return;
            }
            selectedDevice = Mathf.Clamp(selectedDevice, 0, devices.Length - 1);
            StartCamera();
        }

        private void StartCamera()
        {
            StopCamera();
            if (devices.Length == 0) return;
            cameraTexture = new WebCamTexture(devices[selectedDevice].name, 640, 480, 30);
            cameraTexture.Play();
            status = "Starting " + devices[selectedDevice].name + "…";
        }

        private void StopCamera()
        {
            if (cameraTexture == null) return;
            if (cameraTexture.isPlaying) cameraTexture.Stop();
            Destroy(cameraTexture);
            cameraTexture = null;
        }

        private void StartPythonBridge()
        {
#if UNITY_EDITOR_WIN
            // In the Editor, start the source Python helper. A packaged Windows build
            // instead starts the prebuilt helper executable from StreamingAssets.
            string scriptPath = Path.Combine(Application.dataPath, "ASLGuide", "desktop_landmark_server.py");
            string taskPath = Path.Combine(Application.dataPath, "ASLGuide", "hand_landmarker.task");
            string executablePath = "python";
            string arguments = "-u \"" + scriptPath + "\" --port " + PythonPort + " --task \"" + taskPath + "\"";
            string workingDirectory = Path.GetDirectoryName(scriptPath);
#else
            string bridgeDirectory = Path.Combine(Application.streamingAssetsPath, "ASLHandBridge");
            string executablePath = Path.Combine(bridgeDirectory, "ASLHandBridge.exe");
            string taskPath = Path.Combine(bridgeDirectory, "hand_landmarker.task");
            string arguments = "--port " + PythonPort + " --task \"" + taskPath + "\"";
            string workingDirectory = bridgeDirectory;
#endif
#if UNITY_EDITOR_WIN
            if (!File.Exists(scriptPath) || !File.Exists(taskPath))
            {
                status = "Desktop MediaPipe helper files are missing from Assets/ASLGuide.";
                return;
            }
#else
            if (!File.Exists(executablePath) || !File.Exists(taskPath))
            {
                status = "Bundled hand tracking helper is missing. Rebuild the demo folder.";
                return;
            }
#endif

            try
            {
                var startInfo = new ProcessStartInfo
                {
                    FileName = executablePath,
                    Arguments = arguments,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WorkingDirectory = workingDirectory
                };
                bridgeProcess = Process.Start(startInfo);
                sendSocket = new UdpClient();
                receiveSocket = new UdpClient(new IPEndPoint(IPAddress.Loopback, 0));
                int replyPort = ((IPEndPoint)receiveSocket.Client.LocalEndPoint).Port;
                receiveRunning = true;
                receiveThread = new Thread(ReceiveResults) { IsBackground = true, Name = "ASL desktop results" };
                receiveThread.Start();
                // The helper replies to this temporary loopback UDP port rather than
                // requiring a second fixed port to be available.
                replyPortBytes = BitConverter.GetBytes(replyPort);
                status = "Waiting for hand tracking…";
            }
            catch (Exception exception)
            {
                status = "Could not start the hand tracking helper: " + exception.Message;
            }
        }

        private byte[] replyPortBytes;

        private void ReceiveResults()
        {
            IPEndPoint endpoint = new IPEndPoint(IPAddress.Any, 0);
            try
            {
                while (receiveRunning)
                {
                    byte[] response = receiveSocket.Receive(ref endpoint);
                    // Response wire format is little-endian uint32 sequence, byte found,
                    // then 42 float32 values (4 + 1 + 168 = 173 bytes).
                    if (response.Length != 173) continue;
                    uint responseSequence = BitConverter.ToUInt32(response, 0);
                    bool found = response[4] != 0;
                    var values = new float[42];
                    if (found)
                        for (int i = 0; i < values.Length; i++)
                            values[i] = BitConverter.ToSingle(response, 5 + i * 4);
                    lock (resultLock)
                    {
                        // The network thread only publishes a snapshot. Unity objects and
                        // game/UI state are updated later on the main thread.
                        pendingSequence = responseSequence;
                        pendingHand = found;
                        pendingFeatures = values;
                    }
                }
            }
            catch (ObjectDisposedException) { }
            catch (SocketException) { }
        }

        private void Update()
        {
            // First apply the latest async helper response, then prepare/send a new camera frame.
            ApplyDetectionResult();
            if (cameraTexture == null || !cameraTexture.isPlaying || !cameraTexture.didUpdateThisFrame)
                return;
            if (cameraTexture.width <= 16 || cameraTexture.height <= 16) return;

            int width = cameraTexture.width;
            int height = cameraTexture.height;
            if (cameraPixels == null || cameraPixels.Length != width * height)
                cameraPixels = new Color32[width * height];
            cameraTexture.GetPixels32(cameraPixels);

            int rotation = NormalizeRotation(cameraTexture.videoRotationAngle);
            bool mirrored = cameraTexture.videoVerticallyMirrored;
            int orientedWidth = rotation == 90 || rotation == 270 ? height : width;
            int orientedHeight = rotation == 90 || rotation == 270 ? width : height;
            EnsureTextures(orientedWidth, orientedHeight);

            for (int y = 0; y < orientedHeight; y++)
            {
                int destinationY = orientedHeight - 1 - y;
                for (int x = 0; x < orientedWidth; x++)
                    previewPixels[destinationY * orientedWidth + x] =
                        cameraPixels[GetSourcePixelIndex(x, y, width, height, rotation, mirrored)];
            }
            previewTexture.SetPixels32(previewPixels);
            previewTexture.Apply(false, false);

            if (Time.realtimeSinceStartup >= nextInferenceTime && sendSocket != null)
            {
                nextInferenceTime = Time.realtimeSinceStartup + InferenceInterval;
                SendFrame(orientedWidth, orientedHeight, width, height, rotation, mirrored);
            }
            if (bridgeProcess != null && bridgeProcess.HasExited)
                status = "Hand tracking helper stopped. Restart the demo and try again.";
            else if (features == null)
                status = bridgeHasResponded
                    ? "No hand detected. Keep all fingertips and the wrist in view."
                    : "Waiting for hand tracking. Show one full hand.";
        }

        private void EnsureTextures(int width, int height)
        {
            if (previewTexture == null || previewWidth != width || previewHeight != height)
            {
                if (previewTexture != null) Destroy(previewTexture);
                previewWidth = width;
                previewHeight = height;
                previewTexture = new Texture2D(width, height, TextureFormat.RGBA32, false);
                previewPixels = new Color32[width * height];
            }
            if (modelTexture == null)
            {
                modelTexture = new Texture2D(ModelSize, ModelSize, TextureFormat.RGBA32, false);
                modelPixels = new Color32[ModelSize * ModelSize];
            }
        }

        private void SendFrame(int orientedWidth, int orientedHeight, int sourceWidth, int sourceHeight,
            int rotation, bool mirrored)
        {
            // Downsample to a square with gray letterboxing, matching the Android detector input.
            float resizeScale = Mathf.Min(ModelSize / (float)orientedWidth, ModelSize / (float)orientedHeight);
            int resizedWidth = Mathf.Max(1, Mathf.RoundToInt(orientedWidth * resizeScale));
            int resizedHeight = Mathf.Max(1, Mathf.RoundToInt(orientedHeight * resizeScale));
            int offsetX = (ModelSize - resizedWidth) / 2;
            int offsetY = (ModelSize - resizedHeight) / 2;
            var background = new Color32(127, 127, 127, 255);
            for (int i = 0; i < modelPixels.Length; i++) modelPixels[i] = background;
            for (int y = 0; y < resizedHeight; y++)
            {
                int orientedY = Mathf.Clamp(y * orientedHeight / resizedHeight, 0, orientedHeight - 1);
                int destinationY = ModelSize - 1 - (y + offsetY);
                for (int x = 0; x < resizedWidth; x++)
                {
                    int orientedX = Mathf.Clamp(x * orientedWidth / resizedWidth, 0, orientedWidth - 1);
                    int source = GetSourcePixelIndex(orientedX, orientedY, sourceWidth, sourceHeight,
                        rotation, mirrored);
                    modelPixels[destinationY * ModelSize + x + offsetX] = cameraPixels[source];
                }
            }
            modelTexture.SetPixels32(modelPixels);
            modelTexture.Apply(false, false);
            // JPEG keeps the local UDP request compact; the Python service decodes it before
            // MediaPipe processing. Keep the datagram within the UDP payload limit.
            byte[] jpeg = modelTexture.EncodeToJPG(72);
            if (jpeg.Length + 8 > 65507) return;

            uint currentSequence = ++sequence;
            byte[] packet = new byte[jpeg.Length + 8];
            // Request header: uint32 frame sequence + uint32 reply port, followed by JPEG bytes.
            // The sequence lets Unity ignore stale results if frames finish out of order.
            Buffer.BlockCopy(BitConverter.GetBytes(currentSequence), 0, packet, 0, 4);
            Buffer.BlockCopy(replyPortBytes, 0, packet, 4, 4);
            Buffer.BlockCopy(jpeg, 0, packet, 8, jpeg.Length);
            try { sendSocket.Send(packet, packet.Length, new IPEndPoint(IPAddress.Loopback, PythonPort)); }
            catch (SocketException) { status = "Waiting for desktop MediaPipe…"; }
        }

        private void ApplyDetectionResult()
        {
            float[] newFeatures = null;
            bool found = false;
            uint responseSequence = 0;
            lock (resultLock)
            {
                // Consume each reply once and preserve its sequence to avoid applying duplicates.
                if (pendingSequence == 0 || pendingSequence == lastAppliedSequence) return;
                responseSequence = pendingSequence;
                found = pendingHand;
                newFeatures = pendingFeatures;
                pendingSequence = 0;
                lastAppliedSequence = responseSequence;
            }
            if (!found)
            {
                features = null;
                prediction = "—";
                confidence = 0f;
                status = "No hand detected. Keep all fingertips and the wrist in view.";
                if (wordBoard != null) wordBoard.ReceiveFrame(null, 0f, false);
                return;
            }

            features = newFeatures;
            string label;
            // Only landmarks cross the bridge. The converted ASLF forest runs in Unity,
            // using the same feature vector as the Python-trained classifier.
            if (classifier != null && classifier.TryPredict(features, out label, out confidence))
            {
                prediction = label;
                status = confidence >= 0.85f ? "High confidence — hold steady" : "Keep signing until confidence reaches 85%";
                if (wordBoard != null) wordBoard.ReceiveFrame(label, confidence, true);
            }
            else
            {
                prediction = "—";
                confidence = 0f;
                status = classifier == null ? "Loading the ASL classifier…" : "Could not classify landmarks.";
                if (wordBoard != null) wordBoard.ReceiveFrame(null, 0f, false);
            }
            bridgeHasResponded = true;
        }

        private static int NormalizeRotation(int degrees)
        {
            int normalized = ((degrees % 360) + 360) % 360;
            return Mathf.RoundToInt(normalized / 90f) % 4 * 90;
        }

        private static int GetSourcePixelIndex(int x, int y, int sourceWidth, int sourceHeight,
            int clockwiseRotation, bool mirroredVertically)
        {
            // Undo camera rotation/mirroring to sample the source buffer for both preview and model.
            int sourceX;
            int sourceY;
            switch (clockwiseRotation)
            {
                case 90: sourceX = y; sourceY = sourceHeight - 1 - x; break;
                case 180: sourceX = sourceWidth - 1 - x; sourceY = sourceHeight - 1 - y; break;
                case 270: sourceX = sourceWidth - 1 - y; sourceY = x; break;
                default: sourceX = x; sourceY = y; break;
            }
            if (mirroredVertically) sourceY = sourceHeight - 1 - sourceY;
            return (sourceHeight - 1 - sourceY) * sourceWidth + sourceX;
        }
#endif

        private void OnGUI()
        {
            // Left panel is live camera/model feedback; the word board draws its UI on the right.
            float scale = Mathf.Clamp(Mathf.Min(Screen.width / 1600f, Screen.height / 900f), 0.58f, 1.15f);
            EnsureStyles(scale);
            GUI.color = Color.white;

#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
            float leftWidth = Screen.width * 0.5f;
            DrawPanel(new Rect(0f, 0f, leftWidth, Screen.height), new Color(0.055f, 0.075f, 0.12f));
            DrawPanel(new Rect(leftWidth - 1f, 0f, 2f, Screen.height), new Color(0.22f, 0.31f, 0.40f));
            float pad = 22f * scale;
            float contentWidth = leftWidth - pad * 2f;
            GUI.Label(new Rect(pad, 20f * scale, contentWidth, 38f * scale), "ASL LIVE STUDIO", headingStyle);
            if (GUI.Button(new Rect(pad, 61f * scale, 138f * scale, 36f * scale),
                    devices.Length == 0 ? "Find camera" : "Refresh"))
                RefreshCameras();
            if (devices.Length > 0)
            {
                string deviceLabel = "Webcam: " + devices[selectedDevice].name + "  ›";
                if (GUI.Button(new Rect(pad + 148f * scale, 61f * scale, contentWidth - 148f * scale, 36f * scale), deviceLabel))
                {
                    selectedDevice = (selectedDevice + 1) % devices.Length;
                    StartCamera();
                }
            }

            GUI.Label(new Rect(pad, 102f * scale, contentWidth, 24f * scale), "CAMERA + LANDMARKS", statusStyle);
            if (previewTexture != null)
            {
                Rect preview = FitRect(new Rect(pad, 128f * scale, contentWidth,
                    Screen.height * 0.54f), previewWidth, previewHeight);
                DrawPanel(preview, new Color(0.025f, 0.035f, 0.06f));
                GUI.DrawTexture(preview, previewTexture, ScaleMode.StretchToFill, false);
                DrawSkeleton(preview, scale);
            }

            float panelY = Screen.height * 0.72f;
            GUI.Label(new Rect(pad, panelY, contentWidth, 29f * scale), status, statusStyle);
            GUI.Label(new Rect(pad, panelY + 28f * scale, contentWidth, 74f * scale),
                prediction == "—" ? prediction : prediction + "   " + confidence.ToString("P0"), predictionStyle);
            GUI.Label(new Rect(pad, Screen.height - 52f * scale, contentWidth, 35f * scale),
                "Hold a clear sign steady. A selected word accepts letters at 85% confidence.", statusStyle);
#else
            GUI.Label(new Rect(24 * scale, 20 * scale, Screen.width - 48 * scale, 48 * scale),
                "Run the Windows demo to use a connected webcam.", headingStyle);
#endif
        }

        private void DrawPanel(Rect rect, Color color)
        {
            if (whitePixel == null) return;
            Color previous = GUI.color;
            GUI.color = color;
            GUI.DrawTexture(rect, whitePixel);
            GUI.color = previous;
        }

        private void EnsureStyles(float scale)
        {
            if (headingStyle != null) return;
            headingStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = Mathf.RoundToInt(26 * scale), fontStyle = FontStyle.Bold,
                normal = { textColor = Color.white }
            };
            statusStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = Mathf.RoundToInt(18 * scale),
                normal = { textColor = new Color(0.9f, 0.93f, 0.98f) }
            };
            predictionStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = Mathf.RoundToInt(60 * scale), fontStyle = FontStyle.Bold,
                normal = { textColor = new Color(0.45f, 1f, 0.77f) }
            };
        }

#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
        private static Rect FitRect(Rect bounds, int width, int height)
        {
            if (width <= 0 || height <= 0) return bounds;
            float fit = Mathf.Min(bounds.width / width, bounds.height / height);
            float fittedWidth = width * fit;
            float fittedHeight = height * fit;
            return new Rect(bounds.x + (bounds.width - fittedWidth) * 0.5f,
                bounds.y + (bounds.height - fittedHeight) * 0.5f, fittedWidth, fittedHeight);
        }

        private void DrawSkeleton(Rect preview, float scale)
        {
            if (features == null || features.Length != 42 || whitePixel == null) return;
            float size = Mathf.Min(preview.width, preview.height) * 0.55f;
            Vector2 origin = new Vector2(preview.center.x - size * 0.5f,
                preview.center.y - size * 0.5f);
            var points = new Vector2[21];
            for (int i = 0; i < points.Length; i++)
                points[i] = origin + new Vector2(features[i * 2] * size, features[i * 2 + 1] * size);
            int[,] bones = {
                {0,1},{1,2},{2,3},{3,4}, {0,5},{5,6},{6,7},{7,8},
                {0,9},{9,10},{10,11},{11,12}, {0,13},{13,14},{14,15},{15,16},
                {0,17},{17,18},{18,19},{19,20}, {5,9},{9,13},{13,17}
            };
            GUI.color = new Color(0.2f, 0.95f, 1f, 0.93f);
            for (int i = 0; i < bones.GetLength(0); i++)
                DrawBone(points[bones[i, 0]], points[bones[i, 1]], Mathf.Max(2f * scale, 3f * size / 300f));
            float radius = Mathf.Max(6f * scale, 8f * size / 300f);
            for (int i = 0; i < points.Length; i++)
            {
                GUI.color = i == 0 ? new Color(1f, 0.68f, 0.15f, 1f) : Color.white;
                GUI.DrawTexture(new Rect(points[i].x - radius * 0.5f, points[i].y - radius * 0.5f,
                    radius, radius), whitePixel);
            }
            GUI.color = Color.white;
            GUI.Label(new Rect(preview.x + 10 * scale, preview.y + 10 * scale, 180 * scale, 26 * scale),
                "LANDMARK POSE", statusStyle);
        }

        private void DrawBone(Vector2 from, Vector2 to, float thickness)
        {
            Vector2 delta = to - from;
            float length = delta.magnitude;
            if (length < 0.01f) return;
            float angle = Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg;
            GUIUtility.RotateAroundPivot(angle, from);
            GUI.DrawTexture(new Rect(from.x, from.y - thickness * 0.5f, length, thickness), whitePixel);
            GUIUtility.RotateAroundPivot(-angle, from);
        }
#endif

        private void OnDestroy()
        {
#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
            // Stop the receiver before closing sockets, then join the worker and stop its helper process.
            receiveRunning = false;
            if (receiveSocket != null) receiveSocket.Close();
            if (sendSocket != null) sendSocket.Close();
            if (receiveThread != null && receiveThread.IsAlive) receiveThread.Join(250);
            if (bridgeProcess != null)
            {
                try { if (!bridgeProcess.HasExited) bridgeProcess.Kill(); }
                catch (InvalidOperationException) { }
                bridgeProcess.Dispose();
                bridgeProcess = null;
            }
            StopCamera();
#endif
            if (previewTexture != null) Destroy(previewTexture);
            if (modelTexture != null) Destroy(modelTexture);
            if (whitePixel != null) Destroy(whitePixel);
        }
    }
}
