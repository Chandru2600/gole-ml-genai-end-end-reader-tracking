"""Dedicated sequential Q1 latency benchmark: single process, model loaded once (load timed separately, excluded), 5 warm-up, n=100 regression-set images, wall time per predict_image."""
import csv, json, os, platform, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
from pipeline import predict_image, load_model
ROOT=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
t0=time.perf_counter(); model=load_model(); load_s=time.perf_counter()-t0
rows=list(csv.DictReader(open(os.path.join(ROOT,"data/labels_fresh_v2/annotations.csv"))))[:100]
paths=[os.path.join(ROOT,"data/labels_fresh_v2",r["image_id"]) for r in rows]
for p in paths[:5]: predict_image(p, model=model)
times=[]
for p in paths:
    t=time.perf_counter(); predict_image(p, model=model); times.append((time.perf_counter()-t)*1000)
s=sorted(times)
def pct(q): return s[min(len(s)-1,int(q*len(s)))]
out={"methodology":"single-process sequential wall-clock per image, frozen final pipeline, model loaded once before timing (load excluded, reported separately), 5 warm-up images, n=100 first images of regression set data/labels_fresh_v2","hardware":platform.processor() or platform.machine(),"cpu_count":os.cpu_count(),"model_load_s":round(load_s,3),"n":len(times),"mean_ms":round(statistics.mean(times),2),"median_ms":round(statistics.median(times),2),"p95_ms":round(pct(0.95),2),"min_ms":round(min(times),2),"max_ms":round(max(times),2),"raw_ms":[round(x,2) for x in times]}
json.dump(out,open(os.path.join(ROOT,"results/q1_latency_benchmark.json"),"w"),indent=2)
print({k:v for k,v in out.items() if k!="raw_ms"})
