import numpy as np
from .eval_proposal import ANETproposal
from .eval_detection import ANETdetection
# from .postprocess_utils import multithread_detection , get_infer_dict, load_json
import os
from joblib import Parallel, delayed
import json
import pandas as pd
from tqdm import tqdm

AR_PROPOSAL_COUNTS = (50, 20, 10, 5)
# AR_PROPOSAL_COUNTS = (100, 50, 20, 10)
# def run_evaluation(ground_truth_file, proposal_file, dataset_name='',
#                    max_avg_nr_proposal=100,
#                    tiou_thre=np.linspace(0.5, 1.0, 11), subset='test'):
#     anet_proposal = ANETproposal(ground_truth_file, proposal_file,
#                                  dataset_name=dataset_name,
#                                  tiou_thresholds=tiou_thre, max_avg_nr_proposals=max_avg_nr_proposal,
#                                  subset=subset, verbose=True, check_status=False)

#     anet_proposal.evaluate()

#     recall = anet_proposal.recall
#     average_recall = anet_proposal.avg_recall
#     average_nr_proposal = anet_proposal.proposals_per_video

#     return (average_nr_proposal, average_recall, recall)

def load_json(file):
    with open(file) as json_file:
        data = json.load(json_file)
        return data



def evaluation_proposal(gt_filename,pred_filename,tious,subset,max_avg_nr_proposal=100):
    max_avg_nr_proposal = max(AR_PROPOSAL_COUNTS)
    anet_proposal = ANETproposal(gt_filename,pred_filename,
                                tiou_thresholds=tious, max_avg_nr_proposals=max_avg_nr_proposal,
                                subset=subset, verbose=False, check_status=False)

    anet_proposal.evaluate()

    recall = anet_proposal.recall
    average_recall = anet_proposal.avg_recall
    average_nr_proposal = anet_proposal.proposals_per_video

    ar_values = [np.mean(recall[:, count - 1]) for count in AR_PROPOSAL_COUNTS]
    result = 'Proposal: ' + '\t'.join(
        f'AR@{count} {ar * 100:.3f}' for count, ar in zip(AR_PROPOSAL_COUNTS, ar_values)
    )
    print(result)
    with open(pred_filename.replace('.json','.txt'), 'a') as fobj:
        fobj.write(f'{result}\n')
    return np.mean(ar_values) * 100

def evaluation_detection(gt_filename,pred_filename,tious,subset):
    anet_detection = ANETdetection(
    ground_truth_filename=gt_filename,
    prediction_filename=pred_filename,
    tiou_thresholds=tious,
    subset=subset, verbose=True, check_status=False)
    anet_detection.evaluate()

    mAP_at_tIoU = [f'mAP@{t:.2f} {mAP*100:.3f}' for t, mAP in zip(anet_detection.tiou_thresholds, anet_detection.mAP)]
    results = f'Detection: average-mAP {anet_detection.average_mAP*100:.3f} {" ".join(mAP_at_tIoU)}'
    print(results)
    with open(pred_filename.replace('.json','.txt'), 'a') as fobj:
        fobj.write(f'{results}\n')
    return np.mean(anet_detection.mAP)*100


def detection_thread(vid, pred_data, cls_data_cls):
    proposal_list = []
    old_df = pred_data[pred_data.video_name == vid]
    # print(df)
    df = pd.DataFrame()
    df['score'] = old_df.score.values[:]
    df['label'] = old_df.label.values[:]
    df['xmin'] = old_df.xmin.values[:]
    df['xmax'] = old_df.xmax.values[:]
    best_score=np.max(cls_data_cls[vid])
    for j in range(min(100, len(df))):
            tmp_proposal = {}
            tmp_proposal["label"] = 'Fake'
            tmp_proposal["score"] = float(df.score.values[j])*best_score
            tmp_proposal["segment"] = [max(0, df.xmin.values[j]),
                                    df.xmax.values[j]]
            proposal_list.append(tmp_proposal)
    return {vid: proposal_list}

def post_process_multi(pred_data,output_file,cls_score_file=None):
    
    pred_videos = list(pred_data.video_name.values[:])
    pred_videos = set(pred_videos)
    cls_data_cls = {}
    if cls_score_file is not None:
        best_cls = load_json(cls_score_file)
    
        for idx, vid in enumerate(pred_videos):
            if vid in pred_videos:
                cls_data_cls[vid] = best_cls[vid]
    else:
        for idx, vid in enumerate(pred_videos):
            if vid in pred_videos:
                cls_data_cls[vid] = [1,1]        

    parallel = Parallel(n_jobs=int(os.environ.get('EVAL_NUM_WORKERS', '32')), prefer="processes")
    detection = parallel(delayed(detection_thread)(vid, pred_data, cls_data_cls)
                        for vid in tqdm(pred_videos, total=len(pred_videos), desc="Processing videos"))
    detection_dict = {}
    [detection_dict.update(d) for d in detection]

    output_dict = {"version": "ANET v1.3, Lavdf", "results": detection_dict, "external_data": {}}

    with open(output_file, "w") as out:
        json.dump(output_dict, out)
        
        
        
def run_evaluation(preds, ground_truth_file, proposal_file, dataset_name='',
                   max_avg_nr_proposal=100,
                   tiou_thre=np.linspace(0.5, 1.0, 11), subset='test',cls_score_file=None):
    preds = pd.DataFrame({
                'video_name' : preds['video-id'],
                'xmin' : preds['t-start'].tolist(),
                'xmax': preds['t-end'].tolist(),
                'label': preds['label'].tolist(),
                'score': preds['score'].tolist()
            })
    print("saving detection results...")
    post_process_multi(preds,proposal_file,cls_score_file)
    print("evaluion detection results...")
    mAP=evaluation_detection(ground_truth_file,proposal_file,tiou_thre,subset)
    print("evaluion proposal results...")
    mAR=evaluation_proposal(ground_truth_file,proposal_file,tiou_thre,subset,max_avg_nr_proposal)
    return mAP,mAR
    
def run_evaluation_test(ground_truth_file, proposal_file, dataset_name='',
                   max_avg_nr_proposal=100,
                   tiou_thre=np.linspace(0.5, 1.0, 11), subset='test',cls_score_file=None):
    print("evaluion detection results...")
    mAP=evaluation_detection(ground_truth_file,proposal_file,tiou_thre,subset)
    print("evaluion proposal results...")
    mAR=evaluation_proposal(ground_truth_file,proposal_file,tiou_thre,subset,max_avg_nr_proposal)
    return mAP,mAR

