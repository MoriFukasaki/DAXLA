"""Compare original and tiled/temporal inference on identical video intervals."""
import argparse,csv,json,os,subprocess,sys,tempfile
from pathlib import Path
import cv2
import imageio_ffmpeg
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from auto_boxes import detector_python
parser=argparse.ArgumentParser()
parser.add_argument("videos",nargs="+",type=Path)
parser.add_argument("--start",type=float,default=25)
parser.add_argument("--seconds",type=float,default=3)
args=parser.parse_args()
(ROOT/"verification").mkdir(exist_ok=True)
folder=Path(tempfile.mkdtemp(prefix="detection-",dir=ROOT/"verification"))
python=detector_python(True)
env={**os.environ,"IMAGEIO_FFMPEG_EXE":imageio_ffmpeg.get_ffmpeg_exe(),"PYTHONIOENCODING":"utf-8"}
reports=[]
for n,video in enumerate(args.videos,1):
    result={"source":str(video.resolve()),"start":args.start,"seconds":args.seconds}
    images=[]
    for mode in ("raw","improved"):
        output=folder/f"room-{n}-{mode}.mp4"
        cmd=[str(python),str(ROOT/"main_yolo.py"),"--input",str(video.resolve()),"--output",str(output),"--start",str(args.start),"--seconds",str(args.seconds)]
        if mode=="raw":cmd.append("--raw")
        subprocess.run(cmd,env=env,cwd=ROOT,check=True)
        subprocess.run([env["IMAGEIO_FFMPEG_EXE"],"-v","error","-xerror","-i",str(output),"-f","null","-"],check=True)
        with output.with_suffix(".csv").open(encoding="utf-8",newline="") as f:rows=list(csv.DictReader(f))
        stats=json.loads(output.with_suffix(".detection.json").read_text())
        stats["classes"]={name:sum(r["class"]==name and r.get("state")!="predicted" for r in rows) for name in sorted({r["class"] for r in rows})}
        stats["fullyDecoded"]=True
        result[mode]=stats
        cap=cv2.VideoCapture(str(output));cap.set(cv2.CAP_PROP_POS_MSEC,args.seconds*500);ok,frame=cap.read();cap.release()
        if ok:
            cv2.imwrite(str(folder/f"room-{n}-{mode}.jpg"),frame);images.append(frame)
    if len(images)==2:
        cv2.imwrite(str(folder/f"room-{n}-comparison.jpg"),cv2.vconcat(images))
    reports.append(result)
report={"tests":reports,"warning":"Counts are box observations, not unique objects or detection accuracy. No annotated ground truth; more boxes alone does not prove better recall. Raw on top, improved below in comparison images."}
(folder/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print("DETECTION PROOF PASS: "+str(folder),flush=True)
