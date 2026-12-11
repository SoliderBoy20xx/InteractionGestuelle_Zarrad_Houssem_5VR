using UnityEngine;

namespace ASLGuideAttempt
{
    /// <summary>Small desktop prototype: spell a two-letter word with stable ASL letter predictions.</summary>
    public sealed class ASLWordBoardGame : MonoBehaviour
    {
        private const float RequiredConfidence = 0.85f;
        private const float SteadySeconds = 0.70f;
        private const float ReleaseConfidence = 0.60f;
        private const string MismatchMessage = "That sign didn’t match the next letter. Try again.";

private static readonly string[] Words =
{
    "ARCH", "BACH", "BOAR", "COAL",
    "CHIA", "FOAM", "HALO", "HAWK",
    "VIAL", "WOLF", "CROW", "BIAS",
    "CALL", "BLOW", "WHOA", "HOOF"
};

private static readonly string[] WordMasks =
{
    "A*CH", "B*CH", "B*AR", "C**L",
    "C*IA", "F*AM", "H*LO", "H*WK",
    "V*AL", "W*LF", "C*OW", "B*AS",
    "C**L", "B*OW", "W*OA", "H**F"
};

        private static readonly Color Background = new Color(0.055f, 0.075f, 0.12f);
        private static readonly Color Panel = new Color(0.075f, 0.105f, 0.16f);
        private static readonly Color Card = new Color(0.105f, 0.145f, 0.21f);
        private static readonly Color Selected = new Color(0.08f, 0.25f, 0.29f);
        private static readonly Color Complete = new Color(0.09f, 0.25f, 0.20f);
        private static readonly Color Accent = new Color(0.31f, 0.88f, 0.76f);
        private static readonly Color PrimaryText = new Color(0.94f, 0.97f, 1f);
        private static readonly Color SecondaryText = new Color(0.66f, 0.74f, 0.83f);

        private readonly string[] entered = new string[Words.Length];
        private int selectedCell;
        private int completedWords;
        private string message = "Choose a word and sign its letters in order.";
        private Color messageColor = SecondaryText;
        private string steadyLabel;
        private float steadySince;
        private bool waitingForRelease;
        private Texture2D pixel;
        private GUIStyle titleStyle;
        private GUIStyle bodyStyle;
        private GUIStyle cardWordStyle;
        private GUIStyle cardProgressStyle;
        private GUIStyle smallStyle;
        private GUIStyle messageStyle;

        private void Awake()
        {
            selectedCell = 0;
        }

        public void ReceiveFrame(string label, float confidence, bool handDetected)
        {
            // A missing hand or a deliberate confidence dip releases the one-letter lock
            // and restarts the stability timer before another letter can be accepted.
            if (!handDetected)
            {
                ClearMismatchMessage();
                steadyLabel = null;
                steadySince = 0f;
                waitingForRelease = false;
                return;
            }

            if (confidence < ReleaseConfidence)
            {
                ClearMismatchMessage();
                steadyLabel = null;
                steadySince = 0f;
                waitingForRelease = false;
                return;
            }

            if (confidence < RequiredConfidence || string.IsNullOrEmpty(label))
            {
                // Ignore uncertain frames without treating them as a hand release.
                ClearMismatchMessage();
                steadyLabel = null;
                steadySince = 0f;
                return;
            }

            if (label != steadyLabel)
            {
                // A changed prediction starts a fresh hold interval; it must stay consistent.
                steadyLabel = label;
                steadySince = Time.unscaledTime;
                return;
            }

            if (waitingForRelease || selectedCell < 0 || Time.unscaledTime - steadySince < SteadySeconds)
                return;

            // Accept at most one letter per hold. The user must briefly release their hand
            // before a later frame can register another copy of the same sign.
            waitingForRelease = true;
            TryEnterLetter(label);
        }

        private void TryEnterLetter(string label)
        {
            if (selectedCell < 0) return;
            string target = Words[selectedCell];
            string progress = entered[selectedCell] ?? string.Empty;
            if (progress.Length >= target.Length)
            {
                selectedCell = -1;
                return;
            }

            // Compare the predicted single-letter label with the next unfilled word position.
            char expected = target[progress.Length];
            if (label.Length == 1 && char.ToUpperInvariant(label[0]) == expected)
            {
                progress += expected;
                entered[selectedCell] = progress;
                if (progress.Length == target.Length)
                {
                    // Completed words become inactive; the user can then select another tile.
                    completedWords++;
                    message = completedWords == Words.Length
                        ? "Board complete! Nice signing. Press Reset to play again."
                        : target + " complete. Pick another word from the board.";
                    messageColor = Accent;
                    selectedCell = -1;
                }
                else
                {
                    message = "Letter accepted. Continue spelling the word.";
                    messageColor = Accent;
                }
            }
            else
            {
                message = MismatchMessage;
                messageColor = new Color(1f, 0.65f, 0.42f);
            }
        }

        private void ClearMismatchMessage()
        {
            if (message != MismatchMessage) return;
            message = string.Empty;
            messageColor = SecondaryText;
        }

        private void OnGUI()
        {
            float scale = Mathf.Clamp(Mathf.Min(Screen.width / 1600f, Screen.height / 900f), 0.58f, 1.15f);
            EnsureStyles(scale);
            float middle = Screen.width * 0.5f;
            Rect bounds = new Rect(middle, 0f, Screen.width - middle, Screen.height);
            DrawRect(new Rect(0f, 0f, Screen.width, Screen.height), Background);
            DrawRect(bounds, Panel);
            DrawRect(new Rect(middle - 1f, 0f, 2f, Screen.height), new Color(0.22f, 0.31f, 0.40f));

            float pad = 22f * scale;
            float x = middle + pad;
            float width = bounds.width - pad * 2f;
            GUI.Label(new Rect(x, 19f * scale, width, 38f * scale), "SIGNAL WORDS", titleStyle);
            GUI.Label(new Rect(x, 56f * scale, width, 27f * scale),
                "Stars hide letters. Sign each full word to reveal them.", bodyStyle);

            string selectedText = selectedCell >= 0
                ? "Selected " + GetProgressDisplay(selectedCell)
                : "Choose any unfinished word tile to continue.";
            GUI.Label(new Rect(x, 88f * scale, width * 0.72f, 26f * scale), selectedText, smallStyle);
            GUI.Label(new Rect(x + width * 0.68f, 88f * scale, width * 0.32f, 26f * scale),
                completedWords + " / 16", smallStyle);

            float gridTop = 122f * scale;
            float footerHeight = 66f * scale;
            float gap = 9f * scale;
            float availableHeight = Screen.height - gridTop - footerHeight - 18f * scale;
            float cellWidth = (width - gap * 3f) / 4f;
            float cellHeight = Mathf.Min((availableHeight - gap * 3f) / 4f, cellWidth * 0.86f);
            float gridHeight = cellHeight * 4f + gap * 3f;
            float gridY = gridTop + Mathf.Max(0f, (availableHeight - gridHeight) * 0.5f);

            for (int i = 0; i < Words.Length; i++)
            {
                int row = i / 4;
                int column = i % 4;
                Rect tile = new Rect(x + column * (cellWidth + gap), gridY + row * (cellHeight + gap), cellWidth, cellHeight);
                string progress = entered[i] ?? string.Empty;
                bool isComplete = progress.Length == Words[i].Length;
                bool isSelected = selectedCell == i;
                DrawRect(tile, isComplete ? Complete : isSelected ? Selected : Card);
                DrawBorder(tile, isComplete ? Accent : isSelected ? Accent : new Color(0.19f, 0.25f, 0.34f), isSelected ? 2f : 1f);

                if (Event.current.type == EventType.MouseDown && tile.Contains(Event.current.mousePosition) && !isComplete)
                {
                    selectedCell = i;
                    message = "Selected " + WordMasks[i] + ". Sign its letters in order.";
                    messageColor = SecondaryText;
                    Event.current.Use();
                }

                GUI.Label(new Rect(tile.x + 5f, tile.y + cellHeight * 0.10f, cellWidth - 10f, cellHeight * 0.25f),
                    Words[i].Length + " LETTERS", cardWordStyle);
                string shown = GetProgressDisplay(i, true);
                GUI.Label(new Rect(tile.x + 5f, tile.y + cellHeight * 0.43f, cellWidth - 10f, cellHeight * 0.42f),
                    shown, cardProgressStyle);
                if (isSelected && !isComplete)
                {
                    float pitch = cardProgressStyle.fontSize * 0.85f;
                    float currentX = tile.center.x + (progress.Length - (Words[i].Length - 1) * 0.5f) * pitch;
                    DrawRect(new Rect(currentX - 13f * scale, tile.y + cellHeight * 0.79f,
                        26f * scale, 3f * scale), new Color(1f, 0.88f, 0.48f));
                }
                if (isComplete)
                    GUI.Label(new Rect(tile.x + 5f, tile.y + cellHeight * 0.79f, cellWidth - 10f, cellHeight * 0.17f),
                        "DONE", smallStyle);
            }

            float footerY = Screen.height - footerHeight;
            messageStyle.normal.textColor = messageColor;
            GUI.Label(new Rect(x, footerY, width - 126f * scale, 28f * scale), message, messageStyle);
            GUI.Label(new Rect(x, footerY + 29f * scale, width - 126f * scale, 25f * scale),
                waitingForRelease ? "Release your hand briefly before the next letter." : "A letter enters after 85% confidence held steady.", smallStyle);
            if (GUI.Button(new Rect(x + width - 112f * scale, footerY + 6f * scale, 112f * scale, 38f * scale), "Reset board"))
                ResetBoard();
        }

        private void ResetBoard()
        {
            for (int i = 0; i < entered.Length; i++) entered[i] = string.Empty;
            completedWords = 0;
            selectedCell = 0;
            waitingForRelease = false;
            steadyLabel = null;
            message = "Choose a word and sign its letters in order.";
            messageColor = SecondaryText;
        }

        private string GetProgressDisplay(int index, bool highlightNext = false)
        {
            // Entered letters replace their mask; remaining stars stay hidden until signed.
            string progress = entered[index] ?? string.Empty;
            string shown = string.Empty;
            for (int slot = 0; slot < Words[index].Length; slot++)
            {
                if (slot > 0) shown += " ";
                string character = slot < progress.Length ? progress[slot].ToString() : WordMasks[index][slot].ToString();
                bool isEntered = slot < progress.Length;
                bool isCurrent = highlightNext && selectedCell == index && slot == progress.Length && progress.Length < Words[index].Length;
                string color = isEntered ? "#B6FF74" : isCurrent ? "#FFE27A" :
                    WordMasks[index][slot] == '*' ? "#7B8998" : "#4FE0C1";
                shown += "<color=" + color + ">" + character + "</color>";
            }
            return shown;
        }

        private void EnsureStyles(float scale)
        {
            if (titleStyle != null) return;
            titleStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = Mathf.RoundToInt(29f * scale), fontStyle = FontStyle.Bold,
                normal = { textColor = PrimaryText }
            };
            bodyStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = Mathf.RoundToInt(18f * scale), normal = { textColor = SecondaryText }
            };
            smallStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = Mathf.RoundToInt(15f * scale), fontStyle = FontStyle.Bold,
                normal = { textColor = SecondaryText }, wordWrap = true
            };
            cardWordStyle = new GUIStyle(GUI.skin.label)
            {
                alignment = TextAnchor.MiddleCenter,
                fontSize = Mathf.RoundToInt(22f * scale), fontStyle = FontStyle.Bold,
                normal = { textColor = PrimaryText }
            };
            cardProgressStyle = new GUIStyle(GUI.skin.label)
            {
                alignment = TextAnchor.MiddleCenter,
                fontSize = Mathf.RoundToInt(34f * scale), fontStyle = FontStyle.Bold,
                richText = true,
                normal = { textColor = Color.white }
            };
            messageStyle = new GUIStyle(bodyStyle)
            {
                fontSize = Mathf.RoundToInt(18f * scale), fontStyle = FontStyle.Bold, wordWrap = true
            };
            pixel = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            pixel.SetPixel(0, 0, Color.white);
            pixel.Apply(false, true);
        }

        private void DrawRect(Rect rect, Color color)
        {
            if (pixel == null) return;
            Color previous = GUI.color;
            GUI.color = color;
            GUI.DrawTexture(rect, pixel);
            GUI.color = previous;
        }

        private void DrawBorder(Rect rect, Color color, float thickness)
        {
            DrawRect(new Rect(rect.x, rect.y, rect.width, thickness), color);
            DrawRect(new Rect(rect.x, rect.yMax - thickness, rect.width, thickness), color);
            DrawRect(new Rect(rect.x, rect.y, thickness, rect.height), color);
            DrawRect(new Rect(rect.xMax - thickness, rect.y, thickness, rect.height), color);
        }

        private void OnDestroy()
        {
            if (pixel != null) Destroy(pixel);
        }
    }
}
