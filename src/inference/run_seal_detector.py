import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from collections import deque, Counter

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except Exception:
    HAS_MEDIAPIPE = False

# =========================
# CONFIG
# =========================

MODEL_PATH  = "models/checkpoints/seal_model.pt"
BUFFER_SIZE = 5    # temporal smoothing window (frames)
CROP_HANDS  = True # set False to skip MediaPipe hand crop (must match how data was captured)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on:", device)

# =========================
# LOAD MODEL
# =========================

checkpoint  = torch.load(MODEL_PATH, map_location=device, weights_only=False)
classes     = checkpoint["classes"]
num_classes = len(classes)
img_size    = checkpoint.get("img_size", 224)

# Load exact normalization params used during training
mean = checkpoint.get("imagenet_mean", [0.485, 0.456, 0.406])
std  = checkpoint.get("imagenet_std",  [0.229, 0.224, 0.225])

model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

print(f"Loaded {num_classes} classes:", classes)

# =========================
# IMAGE TRANSFORM
# =========================

# Note: ToPILImage() is fed RGB frames (converted from BGR below)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),  # must match training
])

# =========================
# MEDIAPIPE HAND CROPPER
# =========================

class HandCropper:
    def __init__(self, pad_ratio: float = 0.2):
        self.pad_ratio = pad_ratio
        self.hands = None
        if HAS_MEDIAPIPE:
            mp_hands = mp.solutions.hands
            self.hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def crop(self, frame_bgr):
        """Return (cropped_rgb, bbox_or_None). Falls back to full frame if no hands found."""
        if self.hands is None:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), None

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return frame_rgb, None

        x_min, y_min, x_max, y_max = 1.0, 1.0, 0.0, 0.0
        for hand in results.multi_hand_landmarks:
            xs = [lm.x for lm in hand.landmark]
            ys = [lm.y for lm in hand.landmark]
            x_min = min(x_min, min(xs))
            y_min = min(y_min, min(ys))
            x_max = max(x_max, max(xs))
            y_max = max(y_max, max(ys))

        p = self.pad_ratio
        bx1 = max(0, int((x_min - p) * w))
        by1 = max(0, int((y_min - p) * h))
        bx2 = min(w, int((x_max + p) * w))
        by2 = min(h, int((y_max + p) * h))

        if bx2 <= bx1 or by2 <= by1:
            return frame_rgb, None

        crop = frame_rgb[by1:by2, bx1:bx2]
        return crop, (bx1, by1, bx2, by2)


cropper = HandCropper()
crop_mode = CROP_HANDS and HAS_MEDIAPIPE

# =========================
# TEMPORAL SMOOTHING
# =========================

buffer = deque(maxlen=BUFFER_SIZE)

def stable_prediction(label: str, confidence: float):
    buffer.append(label)
    return Counter(buffer).most_common(1)[0][0]

# =========================
# CAMERA LOOP
# =========================

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

print(f"Crop mode: {'ON (MediaPipe)' if crop_mode else 'OFF'}")
print("Press ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # --- Preprocess ---
    bbox = None
    if crop_mode:
        frame_rgb, bbox = cropper.crop(frame)
    else:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # fix BGR→RGB

    img = transform(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs  = model(img)
        probs    = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    pred_label = classes[pred.item()]
    confidence = conf.item() * 100
    stable     = stable_prediction(pred_label, confidence)

    # Draw hand crop bbox if detected
    if bbox is not None:
        bx1, by1, bx2, by2 = bbox
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 255), 2)

    # HUD
    def put(text, y, color=(255, 255, 255)):
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    put(f"Raw:    {pred_label}  ({confidence:.1f}%)", 40,  (0, 255, 255))
    put(f"Stable: {stable}",                          80,  (0, 255, 0))
    put(f"Crop: {'ON' if crop_mode else 'OFF'}  |  ESC to quit", 120, (200, 200, 200))

    cv2.imshow("Seal Detector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:   # ESC
        break
    elif key == ord("c"):
        crop_mode = not crop_mode if HAS_MEDIAPIPE else False

cap.release()
cv2.destroyAllWindows()