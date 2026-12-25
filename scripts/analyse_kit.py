"""Per-condition analysis for user test kit predictions (analysis only;
conditions never used for prediction or tuning)."""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_q1 import _agg
ROOT=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
def main(pred="results/q1_kit_sim_predictions.csv",
         out="results/q1_kit_sim_by_condition.json"):
    rows=list(csv.DictReader(open(os.path.join(ROOT,pred))))
    cond=json.load(open(os.path.join(ROOT,"user_test_kit/conditions.json")))
    for r in rows:
        gid=r["image_id"].replace(".jpg","")
        r["surface"]=cond[gid]["surface"]; r["blur"]=float(cond[gid]["blur"])
        r["brightness"]=cond[gid]["brightness"]
        r["exact"]=r["exact"]=="True"; r["accepted"]=r["accepted"]=="True"
        r["detected"]=r["detected"]=="True"
        r["digit_correct"]=int(r["digit_correct"]); r["digit_total"]=int(r["digit_total"])
        r["cer"]=float(r["cer"])
    def bins(key,edges):
        return {f"{edges[i]}-{edges[i+1]}":_agg([r for r in rows if edges[i]<=r[key]<edges[i+1] or (i==len(edges)-2 and r[key]==edges[i+1])]) for i in range(len(edges)-1)}
    res={"overall":_agg(rows),
         "by_surface":{k:_agg([r for r in rows if r["surface"]==k]) for k in sorted({r["surface"] for r in rows})},
         "by_blur":bins("blur",[0.35,0.5,0.65,0.8,0.9]),
         "by_brightness":bins("brightness",[80,90,95,101]),
         "media_library_15_subset":_agg([r for r in rows if r["image_id"].replace(".jpg","") in
             {f"G-{i:03d}" for i in list(range(40,44))+list(range(110,121))}]),
         "note":"media_library 15 images are byte-identical duplicates of kit sim images (md5-verified); subset reported, not double-counted"}
    json.dump(res,open(os.path.join(ROOT,out),"w"),indent=2)
    print(json.dumps(res,indent=2))
if __name__=="__main__":
    main()
