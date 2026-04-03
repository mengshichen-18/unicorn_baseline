
from transformers import BertTokenizer, RobertaTokenizer, AutoTokenizer, DebertaTokenizer, XLNetTokenizer, DistilBertTokenizer
import torch
import time
import json

import random
import csv
import argparse

from unicorn.model.encoder import (BertEncoder, MPEncoder, DistilBertEncoder, DistilRobertaEncoder, DebertaBaseEncoder, DebertaLargeEncoder,
                   RobertaEncoder, XLNetEncoder)
from unicorn.model.matcher import Classifier, MOEClassifier
from unicorn.model.moe import MoEModule
from unicorn.trainer import evaluate
from unicorn.trainer.evaluate import get_scores_moe, find_best_threshold, metrics_at_threshold
from unicorn.utils.utils import get_data, init_model
from unicorn.dataprocess import predata
from unicorn.utils import param


csv.field_size_limit(500 * 1024 * 1024)
def parse_arguments():
    # argument parsing
    parser = argparse.ArgumentParser(description="Specify Params for Experimental Setting")
    parser.add_argument('--pretrain', default=False, action='store_true',
                        help='Force to pretrain source encoder/moe/classifier')

    parser.add_argument('--seed', type=int, default=42,
                        help="Specify random state")

    parser.add_argument('--train_seed', type=int, default=42,
                        help="Specify random state")

    parser.add_argument('--load', default=False, action='store_true',
                        help="Load saved model")

    parser.add_argument('--model', type=str, default="bert",
                        help="Specify model type")

    parser.add_argument('--max_seq_length', type=int, default=128,
                        help="Specify maximum sequence length")

    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")

    parser.add_argument("--clip_value", type=float, default=0.01,
                        help="lower and upper clip value for disc. weights")

    parser.add_argument('--batch_size', type=int, default=32,
                        help="Specify batch size")

    parser.add_argument('--pre_epochs', type=int, default=10,
                        help="Specify the number of epochs for pretrain")
        
    parser.add_argument('--pre_log_step', type=int, default=10,
                        help="Specify log step size for pretrain")

    parser.add_argument('--log_step', type=int, default=10,
                        help="Specify log step size for adaptation")

    parser.add_argument('--c_learning_rate', type=float, default=3e-6,
                        help="Specify lr for training")

    parser.add_argument('--num_cls', type=int, default=5,
                        help="")
    parser.add_argument('--num_tasks', type=int, default=2,
                        help="")

    parser.add_argument('--resample', type=int, default=0,
                        help="")
    parser.add_argument('--modelname', type=str, default="",
                        help="Specify saved model name")
    parser.add_argument('--ckpt', type=str, default="",
                        help="Specify loaded model name")
    parser.add_argument('--num_data', type=int, default=1000,
                        help="")
    parser.add_argument('--num_k', type=int, default=2,
                        help="")

    parser.add_argument('--scale', type=float, default=20, 
                    help="Use 20 for cossim, and 1 when you work with unnormalized embeddings with dot product")    
    
    parser.add_argument('--wmoe', type=int, default=1, 
                    help="with or without moe")
    parser.add_argument('--expertsnum', type=int, default=6, 
                    help="number of experts")
    parser.add_argument('--size_output', type=int, default=768,
                        help="encoder output size")
    parser.add_argument('--units', type=int, default=768, 
                    help="number of hidden")
    parser.add_argument('--shuffle', type=int, default=0, help="")
    parser.add_argument('--load_balance', type=int, default=0, help="")
    
    parser.add_argument('--dataset_path', type=str, default=None,
                        help="Specify test dataset path")
    parser.add_argument('--valid_dataset_path', type=str, default=None,
                        help="Specify valid dataset path (for threshold search)")
    parser.add_argument('--test_metrics', type=str, default=None,
                        help="Metric for test dataset")
    parser.add_argument('--strict-eval', dest='strict_eval', action='store_true', default=True)
    parser.add_argument('--no-strict-eval', dest='strict_eval', action='store_false')
    
    
    return parser.parse_args()

args = parse_arguments()
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.device_count() > 0:
        torch.cuda.manual_seed_all(seed)

def main():
    if not args.dataset_path:
        print("Need to specify the test data path! ")
        exit(1)
    # argument setting
    print("=== Argument Setting ===")
    print("encoder: " + str(args.model))
    print("max_seq_length: " + str(args.max_seq_length))
    print("batch_size: " + str(args.batch_size))
    set_seed(args.train_seed)

    timing = {}

    t0_model = time.time()
    if args.model in ['roberta', 'distilroberta']:
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    if args.model == 'bert':
        tokenizer = BertTokenizer.from_pretrained('bert-base-multilingual-cased')
    if args.model == 'mpnet':
        tokenizer = AutoTokenizer.from_pretrained('all-mpnet-base-v2')
    if args.model == 'deberta_base':
        tokenizer = DebertaTokenizer.from_pretrained('microsoft/deberta-base')
    if args.model == 'deberta_large':
        tokenizer = DebertaTokenizer.from_pretrained('deberta-large')
    if args.model == 'xlnet':
        tokenizer = XLNetTokenizer.from_pretrained('xlnet-base-cased')
    if args.model == 'distilbert':
        tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    if args.model == 'bert':
        encoder = BertEncoder()
    if args.model == 'mpnet':
        encoder = MPEncoder()
    if args.model == 'deberta_base':
        encoder = DebertaBaseEncoder()
    if args.model == 'deberta_large':
        encoder = DebertaLargeEncoder()
    if args.model == 'xlnet':
        encoder = XLNetEncoder()
    if args.model == 'distilroberta':
        encoder = DistilRobertaEncoder()
    if args.model == 'distilbert':
        encoder = DistilBertEncoder()
    if args.model == 'roberta':
        encoder = RobertaEncoder()
            
    if args.wmoe:
        classifiers = MOEClassifier(args.units) 
    else:
        classifiers = Classifier()
            
    if args.wmoe:
        exp = args.expertsnum
        moelayer = MoEModule(args.size_output,args.units,exp,load_balance=args.load_balance)
    
    if args.load:
        encoder = init_model(args, encoder, restore=args.ckpt+"_"+param.encoder_path)
        classifiers = init_model(args, classifiers, restore=args.ckpt+"_"+param.cls_path)
        if args.wmoe:
            moelayer = init_model(args, moelayer, restore=args.ckpt+"_"+param.moe_path)
    else:
        print("Unable to load the pre-trained Unicorn matching model, the initial Language Model will be used!")
        encoder = init_model(args, encoder)
        classifiers = init_model(args, classifiers)
        if args.wmoe:
            moelayer = init_model(args, moelayer)
    timing['model_loading'] = time.time() - t0_model
    print(f"[TIMING] model_loading: {timing['model_loading']:.2f}s")

    t0_data = time.time()
    # --- load valid data (for threshold search) ---
    valid_sets = []
    valid_data_loaders = []
    if args.valid_dataset_path:
        for p in args.valid_dataset_path.split(" "):
            print("valid data path: ", p)
            valid_sets.append(get_data(p))
        for i in range(len(valid_sets)):
            print("valid dataset ", i+1)
            fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in valid_sets[i] ], [int(x[2]) for x in valid_sets[i]], args.max_seq_length, tokenizer)
            valid_data_loaders.append(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=0))
        print("valid datasets num: ", len(valid_data_loaders))

    # --- load test data ---
    test_sets = []
    for p in args.dataset_path.split(" "):
        print("test data path: ", p)
        test_sets.append(get_data(p))
    
    if args.test_metrics is None:
        test_metrics = ['f1' for i in range(0, len(test_sets))]
    else:
        test_metrics = args.test_metrics.split(" ")

    test_data_loaders = []
    for i in range(len(test_sets)):
        print("test dataset ", i+1)
        fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in test_sets[i] ], [int(x[2]) for x in test_sets[i]], args.max_seq_length, tokenizer)
        test_data_loaders.append(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=0))

    print("test datasets num: ",len(test_data_loaders))
    timing['data_loading'] = time.time() - t0_data
    print(f"[TIMING] data_loading: {timing['data_loading']:.2f}s")

    t0_eval = time.time()
    f1s = []
    recalls = []
    accs = []
    aucs = []
    f1s_default = []
    best_thresholds = []
    strict_eval_rows = []
    for k in range(len(test_data_loaders)):
        print("test datasets : ",k+1)
        if test_metrics[k]=='hit':
            prob = evaluate.evaluate_moe(encoder, moelayer, classifiers, test_data_loaders[k], args=args, flag="get_prob", prob_name="prob.json")
            evaluate.calculate_hits_k(test_sets[k], prob)
        else:
            best_thr = 0.5
            val_m = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0, "auc": 0.0}
            if k < len(valid_data_loaders):
                val_scores, val_labels = get_scores_moe(encoder, moelayer, classifiers, valid_data_loaders[k], args=args)
                if args.strict_eval:
                    best_thr, best_val_f1 = find_best_threshold(val_labels, val_scores)
                else:
                    best_thr = 0.5
                    best_val_f1 = metrics_at_threshold(val_labels, val_scores, threshold=0.5)["f1"]
                val_m_default = metrics_at_threshold(val_labels, val_scores, threshold=0.5)
                val_m = metrics_at_threshold(val_labels, val_scores, threshold=best_thr)
                print(f"[Task {k+1}] Best threshold on val: {best_thr:.3f} (Val F1: {best_val_f1:.4f}, Val F1@0.5: {val_m_default['f1']:.4f})")
            else:
                print(f"[Task {k+1}] No valid data, using default threshold 0.5")
            best_thresholds.append(best_thr)

            test_scores, test_labels = get_scores_moe(encoder, moelayer, classifiers, test_data_loaders[k], args=args)
            test_m = metrics_at_threshold(test_labels, test_scores, threshold=best_thr)
            test_m_default = metrics_at_threshold(test_labels, test_scores, threshold=0.5)

            print(
                f"[Task {k+1}] Test Metrics (threshold={best_thr:.3f}): "
                f"F1={test_m['f1']:.4f} P={test_m['precision']:.4f} R={test_m['recall']:.4f} "
                f"Acc={test_m['accuracy']:.4f} AUC={test_m['auc']:.4f}"
            )
            print(
                f"[Task {k+1}] Test Metrics (threshold=0.5):   "
                f"F1={test_m_default['f1']:.4f} P={test_m_default['precision']:.4f} R={test_m_default['recall']:.4f} "
                f"Acc={test_m_default['accuracy']:.4f} AUC={test_m_default['auc']:.4f}"
            )

            f1s.append(test_m['f1'])
            recalls.append(test_m['recall'])
            accs.append(test_m['accuracy'])
            aucs.append(test_m['auc'])
            f1s_default.append(test_m_default['f1'])
            valid_total = len(valid_sets[k]) if k < len(valid_sets) else 0
            test_total = len(test_sets[k]) if k < len(test_sets) else len(test_labels)
            valid_used = len(val_labels) if k < len(valid_data_loaders) else 0
            test_used = len(test_labels)
            strict_eval_rows.append(
                {
                    "enabled": bool(args.strict_eval),
                    "threshold_source": "validate",
                    "threshold": float(best_thr),
                    "valid_metrics": {
                        "f1": float(val_m["f1"]),
                        "precision": float(val_m["precision"]),
                        "recall": float(val_m["recall"]),
                        "accuracy": float(val_m["accuracy"]),
                        "auc": float(val_m.get("auc", 0.0)),
                    },
                    "test_metrics": {
                        "f1": float(test_m["f1"]),
                        "precision": float(test_m["precision"]),
                        "recall": float(test_m["recall"]),
                        "accuracy": float(test_m["accuracy"]),
                        "auc": float(test_m.get("auc", 0.0)),
                    },
                    "coverage": {
                        "valid_total": int(valid_total),
                        "valid_used": int(valid_used),
                        "test_total": int(test_total),
                        "test_used": int(test_used),
                    },
                    "skipped": {
                        "valid": int(max(0, valid_total - valid_used)),
                        "test": int(max(0, test_total - test_used)),
                    },
                    "failed": {"valid": 0, "test": 0},
                }
            )

    timing['threshold_search_and_test'] = time.time() - t0_eval
    print(f"[TIMING] threshold_search_and_test: {timing['threshold_search_and_test']:.2f}s")

    timing['total'] = timing['model_loading'] + timing['data_loading'] + timing['threshold_search_and_test']
    print(f"[TIMING] total: {timing['total']:.2f}s")
    print(f"[TIMING_JSON] {timing}")

    print("Best Thresholds: ", best_thresholds)
    print("F1 (best threshold): ", f1s)
    print("F1 (default 0.5):    ", f1s_default)
    print("Recall: ", recalls)
    print("ACC.", accs)
    print("AUC.", aucs)
    print("[STRICT_EVAL_JSON] " + json.dumps({"enabled": bool(args.strict_eval), "tasks": strict_eval_rows}, ensure_ascii=False))
                
                

if __name__ == '__main__':
    main()
