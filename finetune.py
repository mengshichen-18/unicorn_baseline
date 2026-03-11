
from transformers import BertTokenizer, RobertaTokenizer, AutoTokenizer, DebertaTokenizer, XLNetTokenizer, DistilBertTokenizer
import torch
import time

import random
import csv
import argparse

from unicorn.model.encoder import (BertEncoder, MPEncoder, DistilBertEncoder, DistilRobertaEncoder, DebertaBaseEncoder, DebertaLargeEncoder,
                   RobertaEncoder, XLNetEncoder)
from unicorn.model.matcher import Classifier, MOEClassifier
from unicorn.model import moe
from unicorn.trainer import pretrain, evaluate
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
    parser.add_argument('--modelname', type=str, default="ft",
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
    parser.add_argument('--balance_loss',type=float,default=0.1, help="")
    parser.add_argument('--entroloss',type=float,default=0.1, help="")    

    parser.add_argument('--train_dataset_path', type=str, default=None,
                        help="Specify train dataset path")
    parser.add_argument('--valid_dataset_path', type=str, default=None,
                        help="Specify valid dataset path")
    parser.add_argument('--test_dataset_path', type=str, default=None,
                        help="Specify test dataset path")
    parser.add_argument('--train_metrics', type=str, default=None,
                        help="Metric for train/valid dataset")
    parser.add_argument('--test_metrics', type=str, default=None,
                        help="Metric for test dataset")
    
    return parser.parse_args()

args = parse_arguments()
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.device_count() > 0:
        torch.cuda.manual_seed_all(seed)

def main():
    if not args.train_dataset_path:
        print("Need to specify the train data path! ")
        exit(1)
    # argument setting
    print("=== Argument Setting ===")
    print("encoder: " + str(args.model))
    print("max_seq_length: " + str(args.max_seq_length))
    print("batch_size: " + str(args.batch_size))
    set_seed(args.train_seed)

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
            
    wmoe = args.wmoe
    if wmoe:
        classifiers = MOEClassifier(args.units) 
    else:
        classifiers = Classifier()
            
    if wmoe:
        exp = args.expertsnum
        moelayer = moe.MoEModule(args.size_output,args.units,exp,load_balance=args.load_balance)
    
    if args.load:
        encoder = init_model(args, encoder, restore=args.ckpt+"_"+param.encoder_path)
        classifiers = init_model(args, classifiers, restore=args.ckpt+"_"+param.cls_path)
        if wmoe:
            moelayer = init_model(args, moelayer, restore=args.ckpt+"_"+param.moe_path)
    else:
        encoder = init_model(args, encoder)
        classifiers = init_model(args, classifiers)
        if wmoe:
            moelayer = init_model(args, moelayer)
            
    timing = {}
    t0_data = time.time()

    train_sets = []
    test_sets = []
    valid_sets = []
    limit = 40000
    
    if not args.shuffle:
        for p in args.train_dataset_path.split(" "):
            print("train data path: ", p)
            train_sets.append(get_data(p,num=limit))
        if args.valid_dataset_path:
            for p in args.valid_dataset_path.split(" "):
                print("valid data path: ", p)
                valid_sets.append(get_data(p,num=limit))
            assert len(train_sets) == len(valid_sets)
        if args.test_dataset_path:
            for p in args.test_dataset_path.split(" "):
                print("test data path: ", p)
                test_sets.append(get_data(p))

        if args.train_metrics is None:
            train_metrics = ['f1' for i in range(0, len(train_sets))]
        else:
            train_metrics = args.train_metrics.split(" ")
        
        if args.test_metrics is None:
            test_metrics = ['f1' for i in range(0, len(test_sets))]
        else:
            test_metrics = args.test_metrics.split(" ")


        train_data_loaders = []
        valid_data_loaders = []
        test_data_loaders = []
        for i in range(len(train_sets)):
            fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in train_sets[i] ], [int(x[2]) for x in train_sets[i]], args.max_seq_length, tokenizer)
            train_data_loaders.append(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=1, seed=args.train_seed))
        for i in range(len(test_sets)):
            fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in test_sets[i] ], [int(x[2]) for x in test_sets[i]], args.max_seq_length, tokenizer)
            test_data_loaders.append(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=0))
        for i in range(len(valid_sets)):
            fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in valid_sets[i] ], [int(x[2]) for x in valid_sets[i]], args.max_seq_length, tokenizer)
            valid_data_loaders.append(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=0))
        print("train datasets num: ",len(train_data_loaders))
        print("test datasets num: ",len(test_data_loaders))
        print("valid datasets num: ",len(valid_data_loaders))

        timing['data_loading'] = time.time() - t0_data
        print(f"[TIMING] data_loading: {timing['data_loading']:.2f}s")

        t0_train = time.time()
        encoder, moelayer, classifiers = pretrain.train_moe(args, encoder, moelayer, classifiers, train_data_loaders, valid_data_loaders, train_metrics)
        timing['training'] = time.time() - t0_train
        print(f"[TIMING] training: {timing['training']:.2f}s")
    
    if args.shuffle:
        for p in args.train_dataset_path.split(" "):
            print("train data path: ", p)
            train_sets.extend(get_data(p,num=limit))
        if args.valid_dataset_path:
            for p in args.valid_dataset_path.split(" "):
                print("valid data path: ", p)
                valid_sets.append(get_data(p,num=limit))
            assert len(train_sets) == len(valid_sets)
        if args.test_dataset_path:
            for p in args.test_dataset_path.split(" "):
                print("test data path: ", p)
                test_sets.append(get_data(p))
            assert len(train_sets) == len(test_sets)

        if args.train_metrics is None:
            train_metrics = ['f1' for i in range(0, len(train_sets))]
        else:
            train_metrics = args.train_metrics.split(" ")
        
        if args.test_metrics is None:
            test_metrics = ['f1' for i in range(0, len(test_sets))]
        else:
            test_metrics = args.test_metrics.split(" ")


        train_data_loaders = []
        valid_data_loaders = []
        test_data_loaders = []
        for i in range(len(train_sets)):
            fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in train_sets[i] ], [int(x[2]) for x in train_sets[i]], args.max_seq_length, tokenizer)
            train_data_loaders.extend(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=1, seed=args.train_seed))
        for i in range(len(test_sets)):
            fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in test_sets[i] ], [int(x[2]) for x in test_sets[i]], args.max_seq_length, tokenizer)
            test_data_loaders.append(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=0))
        for i in range(len(valid_sets)):
            fea = predata.convert_examples_to_features([ [x[0]+" [SEP] "+x[1]] for x in valid_sets[i] ], [int(x[2]) for x in valid_sets[i]], args.max_seq_length, tokenizer)
            valid_data_loaders.append(predata.convert_fea_to_tensor(fea, args.batch_size, do_train=0))
        print("train datasets num: ",len(train_data_loaders))
        print("test datasets num: ",len(test_data_loaders))
        print("valid datasets num: ",len(valid_data_loaders))

        timing['data_loading'] = time.time() - t0_data
        print(f"[TIMING] data_loading: {timing['data_loading']:.2f}s")

        t0_train = time.time()
        encoder, moelayer, classifiers = pretrain.train_moe(args, encoder, moelayer, classifiers, [train_data_loaders], valid_data_loaders, train_metrics)
        timing['training'] = time.time() - t0_train
        print(f"[TIMING] training: {timing['training']:.2f}s")

    t0_threshold = time.time()
    print("test datasets num: ",len(test_data_loaders))
    f1s = []
    recalls = []
    accs = []
    f1s_default = []
    best_thresholds = []
    for k in range(len(test_data_loaders)):
        print("test datasets : ",k+1)
        if test_metrics[k]=='hit':
            prob = evaluate.evaluate_moe(encoder, moelayer, classifiers, test_data_loaders[k], args=args, flag="get_prob", prob_name="prob.json")
            evaluate.calculate_hits_k(test_sets[k], prob)
        else:
            best_thr = 0.5
            if k < len(valid_data_loaders):
                val_scores, val_labels = get_scores_moe(encoder, moelayer, classifiers, valid_data_loaders[k], args=args)
                best_thr, best_val_f1 = find_best_threshold(val_labels, val_scores)
                val_m_default = metrics_at_threshold(val_labels, val_scores, threshold=0.5)
                print(f"[Task {k+1}] Best threshold on val: {best_thr:.3f} (Val F1: {best_val_f1:.4f}, Val F1@0.5: {val_m_default['f1']:.4f})")
            else:
                print(f"[Task {k+1}] No valid data, using default threshold 0.5")
            best_thresholds.append(best_thr)

            test_scores, test_labels = get_scores_moe(encoder, moelayer, classifiers, test_data_loaders[k], args=args)
            test_m = metrics_at_threshold(test_labels, test_scores, threshold=best_thr)
            test_m_default = metrics_at_threshold(test_labels, test_scores, threshold=0.5)

            print(f"[Task {k+1}] Test Metrics (threshold={best_thr:.3f}): F1={test_m['f1']:.4f} P={test_m['precision']:.4f} R={test_m['recall']:.4f} Acc={test_m['accuracy']:.4f}")
            print(f"[Task {k+1}] Test Metrics (threshold=0.5):   F1={test_m_default['f1']:.4f} P={test_m_default['precision']:.4f} R={test_m_default['recall']:.4f} Acc={test_m_default['accuracy']:.4f}")

            f1s.append(test_m['f1'])
            recalls.append(test_m['recall'])
            accs.append(test_m['accuracy'])
            f1s_default.append(test_m_default['f1'])

    timing['threshold_search_and_test'] = time.time() - t0_threshold
    print(f"[TIMING] threshold_search_and_test: {timing['threshold_search_and_test']:.2f}s")

    timing['total'] = timing.get('data_loading', 0) + timing.get('training', 0) + timing['threshold_search_and_test']
    print(f"[TIMING] total: {timing['total']:.2f}s")
    print(f"[TIMING_JSON] {timing}")

    print("Best Thresholds: ", best_thresholds)
    print("F1 (best threshold): ", f1s)
    print("F1 (default 0.5):    ", f1s_default)
    print("Recall: ", recalls)
    print("ACC.", accs)
                
                

if __name__ == '__main__':
    main()
