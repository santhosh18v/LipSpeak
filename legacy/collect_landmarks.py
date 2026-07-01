import cv2, mediapipe as mp, numpy as np, os, sys
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

WORD = sys.argv[1] if len(sys.argv) > 1 else "hello"
SAVE_DIR = f"ldata/{WORD}"
os.makedirs(SAVE_DIR, exist_ok=True)
MODEL_PATH = os.path.expanduser("~/.cache/face_landmarker.task")
LIPS = [61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,185,40,39,37,0,267,269,270,409,415,310,311,312,13,82,81,42,183,78]

latest = None
def on_result(r,_i,_t):
    global latest; latest = r

base_opts = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
opts = vision.FaceLandmarkerOptions(base_options=base_opts,num_faces=1,running_mode=vision.RunningMode.LIVE_STREAM,result_callback=on_result)

existing = len([f for f in os.listdir(SAVE_DIR) if f.endswith('.npy')])
clip_count = existing
recording = False
frames = []

print(f"Word: '{WORD}' | Have: {existing} clips | SPACE=record Q=quit")
cap = cv2.VideoCapture(0)

with vision.FaceLandmarker.create_from_options(opts) as lm:
    ts = 0
    while True:
        ok,frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame,1); h,w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        lm.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts); ts+=1

        landmarks_detected = False
        if latest and latest.face_landmarks:
            lms = latest.face_landmarks[0]
            landmarks_detected = True
            for i in LIPS:
                cv2.circle(frame,(int(lms[i].x*w),int(lms[i].y*h)),2,(0,255,0),-1)
            xs=[int(lms[i].x*w) for i in LIPS];ys=[int(lms[i].y*h) for i in LIPS]
            x1,y1=max(0,min(xs)-20),max(0,min(ys)-20);x2,y2=min(w,max(xs)+20),min(h,max(ys)+20)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,200,255),2)
            if recording:
                coords = [val for i in LIPS for val in (lms[i].x, lms[i].y)]
                frames.append(coords)

        if recording:
            if len(frames) >= 30:
                recording = False
                clip_count += 1
                arr = np.array(frames[:30], dtype=np.float32)
                path = f"{SAVE_DIR}/clip_{clip_count:03d}.npy"
                np.save(path, arr)
                print(f"Saved {path} ({clip_count}/30) shape={arr.shape}")
                frames = []
            status = f"REC {len(frames)}/30" if landmarks_detected else "REC - move face to center!"
            cv2.putText(frame,status,(10,h-20),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
        else:
            cv2.putText(frame,f"SPACE=record '{WORD}' ({clip_count}/30)",(10,h-20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        cv2.putText(frame,f"Word: {WORD}",(w-160,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)
        cv2.imshow(f"Recording landmarks: {WORD}",frame)
        key = cv2.waitKey(1)&0xFF
        if key==ord('q'): break
        elif key==ord(' ') and not recording:
            recording=True; frames=[]; print(f"Recording '{WORD}'...")

cap.release(); cv2.destroyAllWindows()
print(f"Done! {clip_count} clips for '{WORD}'")
