import sys, json
from pathlib import Path
import cv2
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.counter import process_array
from src import classifier, segmentation
from tools.train_candidate_detector import metrics

cv2.setNumThreads(1)
data = root / 'photos_reelles/images/reel_multi'
gt = pd.read_csv(data / 'ground_truth.csv')
boxes = pd.read_csv(root / 'data/annotations_test_400x300.csv')
model = classifier.load()
rows, localized = [], []
fig = root / 'rapport/figures/actualise'
fig.mkdir(parents=True, exist_ok=True)
for _, r in gt.iterrows():
    image = segmentation.load_image(data / r.image)
    for method in ('multiseuil', 'separation'):
        objects, counts, annotated, steps = process_array(image, model, method=method)
        rows.append(dict(image=r.image, methode=method, reel=int(r.total), compte=counts['total'],
                         erreur=abs(int(r.total)-counts['total'])))
        if r.image in set(boxes.image):
            h, w = image.shape[:2]
            truth = boxes[boxes.image == r.image][['x1','y1','x2','y2']].to_numpy()
            # Reconstituer les contours à partir des boîtes pour le calcul de localisation.
            from tools.evaluate_candidate_recall import iou_matrix
            from scipy.optimize import linear_sum_assignment
            pred = objects[['x','y','width','height']].to_numpy(dtype=float, copy=True).reshape(-1,4)
            pred[:,2:] += pred[:,:2]
            pred *= np.array([400/w,300/h,400/w,300/h])
            iou = iou_matrix(pred, truth)
            a,b = linear_sum_assignment(-iou) if iou.size else ([],[])
            vp = sum(iou[i,j] >= .5 for i,j in zip(a,b))
            localized.append(dict(image=r.image,methode=method,VP=int(vp),FP=len(pred)-int(vp),FN=len(truth)-int(vp)))
        if r.image == 'reel_05.jpg' and method == 'separation':
            for key, value in {'original':image,'annotee':annotated,**steps}.items():
                cv2.imwrite(str(fig / (key+'.png')), value)
            objects.to_csv(fig / 'mesures.csv', index=False)
out = root / 'results/rapport_actualise'; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / 'comptages.csv', index=False)
pd.DataFrame(localized).to_csv(out / 'localisation.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(pd.DataFrame(localized).groupby('methode')[['VP','FP','FN']].sum())
