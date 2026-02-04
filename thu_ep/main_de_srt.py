import argparse
import numpy as np
import torch
import os
import scipy.io as sio
import pickle
from torch.utils.data import DataLoader
from io_utils import DEDataset, TrainSampler_sub, smooth_moving_average
from load_data import load_srt_pretrainFeat, load_srt_de
from model import simpleNN3
from simCLR import SimCLR
from train_utils import train_earlyStopping
import random

parser = argparse.ArgumentParser(description='Finetune the pretrained model for EEG emotion recognition')
parser.add_argument('--epochs-finetune', default=100, type=int, metavar='N',
                    help='number of total epochs to run in finetuning')
parser.add_argument('--max-tol', default=30, type=int, metavar='N',
                    help='number of max tolerence for epochs with no val loss decrease in finetuning')
parser.add_argument('--batch-size-finetune', default=270, type=int, metavar='N',
                    help='mini-batch size')
parser.add_argument('--learning-rate-finetune', default=0.0005, type=float, metavar='LR',
                    help='learning rate in finetuning')

parser.add_argument('--gpu-index', default=5, type=int, help='Gpu index.')

parser.add_argument('--epochs-pretrain', default=100, type=int, metavar='N',
                    help='number of total epochs to run in pretraining')
parser.add_argument('--restart_times', default=3, type=int, metavar='N',
                    help='number of total epochs to run in pretraining')
parser.add_argument('--max-tol-pretrain', default=30, type=int, metavar='N',
                    help='number of max tolerence for epochs with no val loss decrease in pretraining')
parser.add_argument('--n-views', default=2, type=int, metavar='N',
                    help=' n views in contrastive learning')
parser.add_argument('--batch-size-pretrain', default=24, type=int, metavar='N',
                    help='mini-batch size')
parser.add_argument('--learning-rate', default=0.0007, type=float, metavar='LR',
                    help='learning rate')
parser.add_argument('--weight-decay', default=0.015, type=float,
                    metavar='W', help='weight decay (default: 0.05)',
                    dest='weight_decay')
parser.add_argument('--temperature', default=0.07, type=float,
                    help='softmax temperature (default: 0.07)')
parser.add_argument('--n-times', default=1, type=int,
                    help='number of sampling times for one sub pair (in one session)')
parser.add_argument('--fp16-precision', action='store_true',
                    help='Whether or not to use 16-bit precision GPU training.')

parser.add_argument('--use-data', default='raw', type=str,
                    help='use what kind of input data')
parser.add_argument('--sample-method', default='cross', type=str,
                    help='how to sample pretrain data')
parser.add_argument('--tuneMode', default='linear', type=str,
                    help='how to finetune the parameters')
parser.add_argument('--hidden-dim', default=30, type=int,
                    help='number of hidden units')
parser.add_argument('--timeLen-pretrain', default=5, type=int,
                    help='time length in seconds of pretraining')
parser.add_argument('--randSeed', default=7, type=int,
                    help='random seed')

parser.add_argument('--timeFilterLen', default=60, type=int,
                    help='time filter length')
parser.add_argument('--n_spatialFilters', default=16, type=int,
                    help='time filter length')
parser.add_argument('--n_timeFilters', default=16, type=int,
                    help='time filter length')
parser.add_argument('--multiFact', default=2, type=int,
                    help='time filter length')
args = parser.parse_args()

random.seed(args.randSeed)
np.random.seed(args.randSeed)
torch.manual_seed(args.randSeed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.set_num_threads(8)

# use_features = 'de'
# data_dir = '/mnt/shenxinke/SRT_emotion/de_lds.mat'
isLds = True
finetune = True
channel_norm = True
time_norm = False
prepSxk = True
stratified = False
isFilt = False
print('stratified', stratified)
print('channel norm', channel_norm)

hidden_dim = args.hidden_dim
fs = 250
label_type = 'cls2'

timeLen = 1
timeStep = 1
filtLen = 1

# if use_features == 'de':
#     data, label_repeat, n_samples = load_seed_de(channel_norm)

args.device = torch.device('cuda')
torch.cuda.set_device(args.gpu_index)

# args.log_dir = 'raw_batch%d_timeLen%d_tf%d_sf%d_multiFact%d_lr%f_wd%f_epochs%d_randSeed%d_accSel_increaseSubNumber' % (
#     args.batch_size_pretrain, timeLen, args.n_timeFilters, args.n_spatialFilters, 
#     args.multiFact, args.learning_rate, args.weight_decay, args.epochs_pretrain, args.randSeed)
# args.log_dir = 'raw_batch24_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed7_accSel'
# save_dir = os.path.join('/mnt/shenxinke/SEED/branch_srt/runs_seed', args.log_dir)
save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_batch24_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed7_accSel'
# save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/baseline_de'

print(args)
print(save_dir)

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

n_subs = 80
n_folds = 5
n_per = int(n_subs / n_folds)

if finetune:
    print('start finetuning')

    for base_long in [60]:
        use_features = 'features1_de_1s_lds.mat'
        print(use_features)
    
        results_finetune = {}
        results_finetune['train_loss_history'], results_finetune['val_loss_history'] = np.zeros((n_folds, args.epochs_finetune)), np.zeros((n_folds, args.epochs_finetune))
        results_finetune['train_acc_history'], results_finetune['val_acc_history'] = np.zeros((n_folds, args.epochs_finetune)), np.zeros((n_folds, args.epochs_finetune))
        results_finetune['best_val_acc'], results_finetune['best_val_loss'] = np.zeros(n_folds), np.zeros(n_folds)
        results_finetune['best_epoch'] = np.zeros(n_folds)
        results_finetune['best_confusion'] = np.zeros((n_folds, 9, 9))

        # save_dir_ft = save_dir
        if not use_features == 'de':
            save_dir_ft = os.path.join(save_dir, 'features1_de_1s_lds_fold%d_pre%d_lr%f_hidden%d_subMean_accSel' % (
                n_folds, args.epochs_finetune, args.learning_rate_finetune, hidden_dim))
            if not os.path.exists(save_dir_ft):
                os.makedirs(save_dir_ft)
        else:
            save_dir_ft = save_dir

        for fold in range(n_folds):
            print('fold', fold)
            args.save_dir_ft = os.path.join(save_dir_ft, str(fold))
            if not os.path.exists(args.save_dir_ft):
                os.makedirs(args.save_dir_ft)

            if use_features == 'de':
                data, label_repeat, n_samples = load_srt_de(data_dir, channel_norm, isLds, isFilt, filtLen, label_type, False)
            else:
                pre_fold = fold
                print('pretrain fold', pre_fold)
                data_dir = os.path.join(save_dir, str(pre_fold), use_features)
                print(data_dir)
                data, label_repeat, n_samples = load_srt_pretrainFeat(data_dir, channel_norm, timeLen, timeStep, isFilt, filtLen, label_type)
            print('data loaded:', data.shape)

            # np.random.seed(fold)
            val_sub = np.arange(n_per*fold, n_per*(fold+1))
            print('val', val_sub)
            train_sub = np.array(list(set(np.arange(n_subs)) - set(val_sub)))
            # train_sub = np.array([1])
            print('train', train_sub)

            # train_sub = np.arange(41, 61)
            data_train = data[list(train_sub), :, :].reshape(-1, data.shape[-1])
            # Select max channels
            # train_mean = np.mean(data_train, axis=0)
            # chn_sel = train_mean > np.median(train_mean)
            # data_train = data_train[:, chn_sel]
            label_train = np.tile(label_repeat, len(train_sub))
            print(data_train.shape, label_train.shape)
            print('label_train length', len(label_train))

            # val_sub = np.arange(61, 80)
            data_val = data[list(val_sub), :, :].reshape(-1, data.shape[-1])
            # Select max channels
            # data_val = data_val[:, chn_sel]
            label_val = np.tile(label_repeat, len(val_sub))
            print('label_val length', len(label_val))

            trainset = DEDataset(data_train, label_train)
            valset = DEDataset(data_val, label_val)
            # print(data_train.shape)

            print(n_samples)
            if stratified: # 没用
                train_sampler = TrainSampler_sub(len(train_sub), n_samples=n_samples, batch_size=args.batch_size_finetune, n_subs=9)
                val_sampler = TrainSampler_sub(len(val_sub), n_samples=n_samples, batch_size=args.batch_size_finetune, n_subs=9)

                train_loader = DataLoader(dataset=trainset, batch_sampler=train_sampler, pin_memory=True, num_workers=8)
                val_loader = DataLoader(dataset=valset, batch_sampler=val_sampler, pin_memory=True, num_workers=8)
            else:
                train_loader = DataLoader(dataset=trainset, batch_size=args.batch_size_finetune, shuffle=True, num_workers=8) # batch_size可以256
                val_loader = DataLoader(dataset=valset, batch_size=args.batch_size_finetune, shuffle=False, num_workers=8) 


            inp_dim = data_train.shape[-1]
            print('input dim:', inp_dim)
            if label_type == 'cls9':
                model = simpleNN3(inp_dim, hidden_dim, 9, 30, stratified).to(args.device)
            else:
                model = simpleNN3(inp_dim, hidden_dim, 2, 30, stratified).to(args.device)
            # model = ConvNet_debug(n_spatialFilters, n_timeFilters, timeFilterLen, hidden_dim, 2, n_channs, data_len).to(args.device)
            print(model)
            para_num = sum([p.data.nelement() for p in model.parameters()])
            print('Total number of parameters:', para_num)

            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate_finetune, weight_decay=0.05)

            print(save_dir_ft)

            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.epochs_finetune, gamma=0.8, last_epoch=-1, verbose=False)
            criterion = torch.nn.CrossEntropyLoss().to(args.device)


            best_epoch, train_loss_history, val_loss_history, train_acc_history, val_acc_history, best_confusion = train_earlyStopping(
                args, train_loader, val_loader, model, criterion, optimizer, scheduler, True)

            results_finetune['train_loss_history'][fold,:], results_finetune['val_loss_history'][fold,:] = train_loss_history, val_loss_history
            results_finetune['train_acc_history'][fold,:], results_finetune['val_acc_history'][fold,:] = train_acc_history, val_acc_history
            results_finetune['best_val_acc'][fold] = results_finetune['val_acc_history'][fold, best_epoch]
            results_finetune['best_val_loss'][fold] = results_finetune['val_loss_history'][fold, best_epoch]
            results_finetune['best_epoch'][fold] = best_epoch
            results_finetune['best_confusion'][fold, :, :] = best_confusion
        
            with open(os.path.join(save_dir_ft, 'results_finetune.pkl'), 'wb') as f:
                pickle.dump(results_finetune, f)
        print(save_dir_ft)
        print(args)

        print('val loss mean: %.3f, std: %.3f; val acc mean: %.3f, std: %.3f' % (
            np.mean(results_finetune['best_val_loss']), np.std(results_finetune['best_val_loss']),
            np.mean(results_finetune['best_val_acc']), np.std(results_finetune['best_val_acc']))
        )