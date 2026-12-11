using System.Collections;
using UnityEngine;
using UnityEngine.Android;

namespace ASLGuideAttempt
{
    /// <summary>Self-starting Android proof of concept. Additive to the project's existing scenes.</summary>
    public sealed class ASLLandmarkDemo : MonoBehaviour
    {
        private const int FrameSize = 256;
        private const float InferenceInterval = 0.22f;
        private const string AndroidBridgeClass = "com.example.aslguide.HandLandmarkerBridge";

        private ASLForestModel classifier;
        private WebCamTexture cameraTexture;
        private Texture2D previewTexture;
        private Texture2D debugPixel;
        private Color32[] cameraPixels;
        private Color32[] previewPixels;
        private sbyte[] rgba;
        private float[] features;
        private float nextInferenceTime;
        private int previewWidth;
        private int previewHeight;
        private string status = "Loading ASL classifier…";
        private string prediction = "—";
        private float confidence;

#if UNITY_ANDROID && !UNITY_EDITOR
        private AndroidJavaObject nativeBridge;
#endif

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Bootstrap()
        {
            // Create this demo only when a scene has not already supplied one.
            if (FindAnyObjectByType<ASLLandmarkDemo>() != null) return;
#if UNITY_EDITOR_WIN
            if (FindAnyObjectByType<ASLDesktopWebcamDemo>() != null) return;
#endif
            var host = new GameObject("ASL Landmark Demo");
            DontDestroyOnLoad(host);
            host.AddComponent<ASLLandmarkDemo>();
        }

        private void Start()
        {
            Application.targetFrameRate = 30;
            // Native MediaPipe returns exactly 21 normalized x/y points as 42 floats.
            rgba = new sbyte[FrameSize * FrameSize * 4];
            debugPixel = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            debugPixel.SetPixel(0, 0, Color.white);
            debugPixel.Apply(false, true);
            // The converted forest binary belongs in StreamingAssets; Unity parses it
            // into trees and performs classification locally (no Python pickle at runtime).
            StartCoroutine(ASLForestModel.Load("asl_landmark_forest.bin", OnModelLoaded));
#if UNITY_ANDROID && !UNITY_EDITOR
            StartCoroutine(StartAndroidCamera());
#else
            status = "Build and run on Android to use MediaPipe camera detection.";
#endif
        }

        private void OnModelLoaded(ASLForestModel model, string error)
        {
            classifier = model;
            if (model == null) status = error;
#if UNITY_ANDROID && !UNITY_EDITOR
            else if (cameraTexture == null) status = "Classifier ready; starting camera…";
#endif
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        private IEnumerator StartAndroidCamera()
        {
            // Request camera access before opening WebCamTexture, and report denial clearly.
            if (!Permission.HasUserAuthorizedPermission(Permission.Camera))
            {
                Permission.RequestUserPermission(Permission.Camera);
                float timeout = Time.realtimeSinceStartup + 20f;
                while (!Permission.HasUserAuthorizedPermission(Permission.Camera)
                       && Time.realtimeSinceStartup < timeout)
                    yield return null;
            }
            if (!Permission.HasUserAuthorizedPermission(Permission.Camera))
            {
                status = "Camera permission was not granted.";
                yield break;
            }

            WebCamDevice[] devices = WebCamTexture.devices;
            if (devices.Length == 0)
            {
                status = "No camera was found on this device.";
                yield break;
            }

            string selectedDevice = devices[0].name;
            // Prefer a rear camera for sign capture; fall back to the first available camera.
            foreach (WebCamDevice device in devices)
            {
                if (!device.isFrontFacing)
                {
                    selectedDevice = device.name;
                    break;
                }
            }

            cameraTexture = new WebCamTexture(selectedDevice, 640, 480, 30);
            cameraTexture.Play();
            status = "Waiting for camera frames…";
            while (cameraTexture.width <= 16 || cameraTexture.height <= 16)
                yield return null;

            using (var unityPlayer = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
            using (var activity = unityPlayer.GetStatic<AndroidJavaObject>("currentActivity"))
            {
                nativeBridge = new AndroidJavaObject(AndroidBridgeClass);
                // This Java bridge runs MediaPipe hand detection and returns the same
                // 42-value normalization used when training the Python classifier.
                bool initialized = nativeBridge.Call<bool>("initialize", activity);
                status = initialized ? "Show one hand clearly to the camera." : "MediaPipe failed to initialize.";
            }
        }

        private void Update()
        {
            // Keep inference paced independently of the camera's frame rate and wait until
            // both the camera and both model components are ready.
            if (cameraTexture == null || !cameraTexture.isPlaying || !cameraTexture.didUpdateThisFrame
                || nativeBridge == null || classifier == null || Time.unscaledTime < nextInferenceTime)
                return;

            nextInferenceTime = Time.unscaledTime + InferenceInterval;
            int width = cameraTexture.width;
            int height = cameraTexture.height;
            if (cameraPixels == null || cameraPixels.Length != width * height)
                cameraPixels = new Color32[width * height];
            cameraTexture.GetPixels32(cameraPixels);

            int rotation = NormalizeRotation(cameraTexture.videoRotationAngle);
            bool flipVertically = cameraTexture.videoVerticallyMirrored;
            int orientedWidth = rotation == 90 || rotation == 270 ? height : width;
            int orientedHeight = rotation == 90 || rotation == 270 ? width : height;

            // Build a correctly oriented preview. GetPixels32 is bottom-up, while the
            // camera rotation metadata is expressed for top-left image coordinates.
            if (previewWidth != orientedWidth || previewHeight != orientedHeight || previewTexture == null)
            {
                if (previewTexture != null) Destroy(previewTexture);
                previewWidth = orientedWidth;
                previewHeight = orientedHeight;
                previewTexture = new Texture2D(previewWidth, previewHeight, TextureFormat.RGBA32, false);
                previewPixels = new Color32[previewWidth * previewHeight];
            }
            for (int y = 0; y < orientedHeight; y++)
            {
                int destinationY = orientedHeight - 1 - y;
                for (int x = 0; x < orientedWidth; x++)
                    previewPixels[destinationY * orientedWidth + x] =
                        cameraPixels[GetSourcePixelIndex(x, y, width, height, rotation, flipVertically)];
            }
            previewTexture.SetPixels32(previewPixels);
            previewTexture.Apply(false, false);

            // Fit the same upright frame into the native detector's fixed 256x256 RGBA
            // input without stretching; gray padding preserves the original aspect ratio.
            float resizeScale = Mathf.Min(FrameSize / (float)orientedWidth, FrameSize / (float)orientedHeight);
            int resizedWidth = Mathf.Max(1, Mathf.RoundToInt(orientedWidth * resizeScale));
            int resizedHeight = Mathf.Max(1, Mathf.RoundToInt(orientedHeight * resizeScale));
            int offsetX = (FrameSize - resizedWidth) / 2;
            int offsetY = (FrameSize - resizedHeight) / 2;
            for (int i = 0; i < rgba.Length; i += 4)
            {
                rgba[i] = 127;
                rgba[i + 1] = 127;
                rgba[i + 2] = 127;
                rgba[i + 3] = -1;
            }
            for (int y = 0; y < resizedHeight; y++)
            {
                int orientedY = Mathf.Clamp(y * orientedHeight / resizedHeight, 0, orientedHeight - 1);
                for (int x = 0; x < resizedWidth; x++)
                {
                    int orientedX = Mathf.Clamp(x * orientedWidth / resizedWidth, 0, orientedWidth - 1);
                    Color32 pixel = cameraPixels[GetSourcePixelIndex(orientedX, orientedY, width, height,
                        rotation, flipVertically)];
                    int target = ((y + offsetY) * FrameSize + x + offsetX) * 4;
                    // Java receives signed bytes, but unchecked preserves each original
                    // 0..255 channel bit pattern expected for RGBA image data.
                    rgba[target] = unchecked((sbyte)pixel.r);
                    rgba[target + 1] = unchecked((sbyte)pixel.g);
                    rgba[target + 2] = unchecked((sbyte)pixel.b);
                    rgba[target + 3] = unchecked((sbyte)pixel.a);
                }
            }

            // Rotation and mirroring have already been applied to the pixels; pass zero
            // additional rotation so the bridge does not orient the image a second time.
            features = nativeBridge.Call<float[]>("detect", rgba, FrameSize, FrameSize, 0);
            if (features == null || features.Length != 42)
            {
                prediction = "—";
                confidence = 0f;
                status = "No hand detected. Keep the full hand in view.";
                return;
            }

            string label;
            if (classifier.TryPredict(features, out label, out confidence))
            {
                prediction = label;
                status = confidence >= 0.35f ? "Sign detected" : "Uncertain — hold the sign steady";
            }
            else
            {
                prediction = "—";
                status = "Could not classify these landmarks.";
            }
        }

        private static int NormalizeRotation(int degrees)
        {
            int normalized = ((degrees % 360) + 360) % 360;
            return Mathf.RoundToInt(normalized / 90f) % 4 * 90;
        }

        private static int GetSourcePixelIndex(int x, int y, int sourceWidth, int sourceHeight,
            int clockwiseRotation, bool mirroredVertically)
        {
            // Map an upright top-left-origin coordinate back into Unity's bottom-up camera buffer.
            int sourceX;
            int sourceY;
            switch (clockwiseRotation)
            {
                case 90:
                    sourceX = y;
                    sourceY = sourceHeight - 1 - x;
                    break;
                case 180:
                    sourceX = sourceWidth - 1 - x;
                    sourceY = sourceHeight - 1 - y;
                    break;
                case 270:
                    sourceX = sourceWidth - 1 - y;
                    sourceY = x;
                    break;
                default:
                    sourceX = x;
                    sourceY = y;
                    break;
            }

            if (mirroredVertically) sourceY = sourceHeight - 1 - sourceY;
            int bottomUpRow = sourceHeight - 1 - sourceY;
            return bottomUpRow * sourceWidth + sourceX;
        }
#endif

        private void OnGUI()
        {
            // This lightweight IMGUI overlay shows the live camera, normalized pose,
            // current model label, and forest vote score.
            float scale = Mathf.Clamp(Screen.width / 900f, 0.75f, 1.4f);
            GUI.skin.label.fontSize = Mathf.RoundToInt(22 * scale);
            GUI.skin.box.fontSize = Mathf.RoundToInt(20 * scale);
            GUI.color = Color.white;
            GUI.Box(new Rect(12 * scale, 12 * scale, Screen.width - 24 * scale, Screen.height - 24 * scale), "");

            if (previewTexture != null)
            {
                float top = 26 * scale;
                float availableHeight = Screen.height * 0.68f;
                Rect previewRect = GetFittedRect(new Rect(20 * scale, top,
                    Screen.width - 40 * scale, availableHeight), previewWidth, previewHeight);
                GUI.DrawTexture(previewRect, previewTexture, ScaleMode.StretchToFill, false);
                DrawLandmarkSkeleton(previewRect);
            }

            float panelY = Screen.height * 0.70f;
            GUI.Label(new Rect(26 * scale, panelY, Screen.width - 52 * scale, 38 * scale), status);
            GUI.skin.label.fontSize = Mathf.RoundToInt(68 * scale);
            GUI.Label(new Rect(26 * scale, panelY + 42 * scale, Screen.width - 52 * scale, 100 * scale),
                prediction == "—" ? prediction : prediction + "   " + confidence.ToString("P0"));
            GUI.skin.label.fontSize = Mathf.RoundToInt(17 * scale);
            GUI.Label(new Rect(26 * scale, Screen.height - 48 * scale, Screen.width - 52 * scale, 30 * scale),
                "Static ASL letters A–Y (J and Z require movement).");
        }

        private static Rect GetFittedRect(Rect bounds, int textureWidth, int textureHeight)
        {
            if (textureWidth <= 0 || textureHeight <= 0) return bounds;
            float fit = Mathf.Min(bounds.width / textureWidth, bounds.height / textureHeight);
            float width = textureWidth * fit;
            float height = textureHeight * fit;
            return new Rect(bounds.x + (bounds.width - width) * 0.5f,
                bounds.y + (bounds.height - height) * 0.5f, width, height);
        }

        private void DrawLandmarkSkeleton(Rect previewRect)
        {
            if (features == null || features.Length != 42 || debugPixel == null) return;

            // The classifier features are normalized to the detected hand's bounding box.
            // Show that relative pose as a centered diagnostic skeleton over the preview.
            float size = Mathf.Min(previewRect.width, previewRect.height) * 0.62f;
            Vector2 origin = new Vector2(previewRect.center.x - size * 0.5f,
                previewRect.center.y - size * 0.5f);
            Vector2[] points = new Vector2[21];
            for (int i = 0; i < points.Length; i++)
                points[i] = origin + new Vector2(features[i * 2] * size, features[i * 2 + 1] * size);

            int[,] bones = {
                {0,1},{1,2},{2,3},{3,4}, {0,5},{5,6},{6,7},{7,8},
                {0,9},{9,10},{10,11},{11,12}, {0,13},{13,14},{14,15},{15,16},
                {0,17},{17,18},{18,19},{19,20}, {5,9},{9,13},{13,17}
            };
            GUI.color = new Color(0.2f, 0.95f, 1f, 0.9f);
            for (int i = 0; i < bones.GetLength(0); i++)
                DrawBone(points[bones[i, 0]], points[bones[i, 1]], Mathf.Max(2f, 3f * size / 300f));

            float radius = Mathf.Max(5f, 8f * size / 300f);
            for (int i = 0; i < points.Length; i++)
            {
                GUI.color = i == 0 ? new Color(1f, 0.68f, 0.15f, 1f) : Color.white;
                GUI.DrawTexture(new Rect(points[i].x - radius * 0.5f, points[i].y - radius * 0.5f,
                    radius, radius), debugPixel);
            }
            GUI.color = Color.white;
            GUI.skin.label.fontSize = Mathf.RoundToInt(14 * Mathf.Clamp(Screen.width / 900f, 0.75f, 1.4f));
            GUI.Label(new Rect(previewRect.x + 8f, previewRect.y + 8f, 190f, 26f), "LANDMARK POSE");
        }

        private void DrawBone(Vector2 from, Vector2 to, float thickness)
        {
            Vector2 delta = to - from;
            float length = delta.magnitude;
            if (length <= 0.01f) return;
            float angle = Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg;
            GUIUtility.RotateAroundPivot(angle, from);
            GUI.DrawTexture(new Rect(from.x, from.y - thickness * 0.5f, length, thickness), debugPixel);
            GUIUtility.RotateAroundPivot(-angle, from);
        }

        private void OnDestroy()
        {
            // Release camera, textures, and the Java bridge when the persistent demo is destroyed.
            if (cameraTexture != null)
            {
                if (cameraTexture.isPlaying) cameraTexture.Stop();
                Destroy(cameraTexture);
            }
            if (previewTexture != null) Destroy(previewTexture);
            if (debugPixel != null) Destroy(debugPixel);
#if UNITY_ANDROID && !UNITY_EDITOR
            if (nativeBridge != null)
            {
                nativeBridge.Call("close");
                nativeBridge.Dispose();
                nativeBridge = null;
            }
#endif
        }
    }
}
