import cv2, mediapipe as mp, numpy as np, os, joblib, subprocess, time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

LIPS = [61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,185,40,39,37,0,267,269,270,409,415,310,311,312,13,82,81,42,183,78]
MODEL_PATH = os.path.expanduser("~/.cache/face_landmarker.task")

data = joblib.load('lipspeak_model.pkl')
clf = data['model']
scaler = data['scaler']
print("Model loaded!")

def extract_features(arr):
    frames = arr.reshape(30, 40, 2)
    features = []
    for frame in frames:
        cx = frame[:,0].mean()
        cy = frame[:,1].mean()
        f = frame.copy()
        f[:,0] -= cx
        f[:,1] -= cy
        scale = np.sqrt(((f**2).sum(axis=1)).mean())
        if scale > 0:
            f /= scale
        features.append(f.flatten())
    features = np.array(features)
    return np.concatenate([
        features.mean(axis=0),
        features.std(axis=0),
        features.max(axis=0),
        features.min(axis=0),
    ])

latest = None
def on_result(r,_i,_t):
    global latest; latest = r

base_opts = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
opts = vision.FaceLandmarkerOptions(base_options=base_opts,num_faces=1,running_mode=vision.RunningMode.LIVE_STREAM,result_callback=on_result)

state="idle";frames=[];last_word="";last_spoken=0;countdown_start=0
cap = cv2.VideoCapture(0)

with vision.FaceLandmarker.create_from_options(opts) as lm:
    ts=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        frame=cv2.flip(frame,1);h,w=frame.shape[:2]
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        lm.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ts);ts+=1

        if latest and latest.face_landmarks:
            lms=latest.face_landmarks[0]
            for i in LIPS:
                cv2.circle(frame,(int(lms[i].x*w),int(lms[i].y*h)),2,(0,255,0),-1)
            xs=[int(lms[i].x*w) for i in LIPS];ys=[int(lms[i].y*h) for i in LIPS]
            x1,y1=max(0,min(xs)-20),max(0,min(ys)-20);x2,y2=min(w,max(xs)+20),min(h,max(ys)+20)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,200,255),2)
            if state=="recording":
                coords=[val for i in LIPS for val in (lms[i].x, lms[i].y)]
                frames.append(coords)

        if state=="idle":
            cv2.putText(frame,"SPACE=speak  Q=quit",(10,h-20),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)
        elif state=="countdown":
            elapsed=time.time()-countdown_start
            remaining=1.5-elapsed
            if remaining<=0:
                state="recording";frames=[];print("Recording...")
            else:
                cv2.putText(frame,f"Get ready... {remaining:.1f}",(10,h-20),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,165,255),2)
        elif state=="recording":
            cv2.putText(frame,f"SPEAK NOW! {len(frames)}/30",(10,h-20),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),2)
            if len(frames)>=30:
                state="idle"
                arr=np.array(frames[:30],dtype=np.float32)
                feat=extract_features(arr)
                feat_scaled=scaler.transform(feat.reshape(1,-1))
                word=clf.predict(feat_scaled)[0]
                prob=clf.predict_proba(feat_scaled).max()
                last_word=f"{word} ({prob*100:.0f}%)"
                print(f"Predicted: {word} ({prob*100:.0f}%)")
                if time.time()-last_spoken>2:
                    subprocess.Popen(['say','-r','150',word])
                    last_spoken=time.time()
                frames=[]

        if last_word:
            prob_val=int(last_word.split('(')[1].replace('%)',''))
            col=(0,255,0) if prob_val>60 else (0,165,255)
            cv2.putText(frame,f">>> {last_word}",(10,h-55),cv2.FONT_HERSHEY_SIMPLEX,0.9,col,2)

        cv2.imshow("LipSpeak - Live",frame)
        key=cv2.waitKey(1)&0xFF
        if key==ord('q'): break
        elif key==ord(' ') and state=="idle":
            state="countdown";countdown_start=time.time();print("Get ready...")

cap.release();cv2.destroyAllWindows()
