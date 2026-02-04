import argparse
import numpy as np
import torch
import os
import scipy.io as sio
import pickle
from torch.utils.data import DataLoader
from io_utils import EmotionDataset
from load_data import load_srt_raw, load_srt_raw_trainVal
from train_utils import train_earlyStopping

import torch.nn as nn
import torch.nn.functional as F
from model import stratified_layerNorm
import random

parser = argparse.ArgumentParser(description='Finetune the pretrained model for EEG emotion recognition')
parser.add_argument('--gpu-index', default=6, type=int, help='Gpu index.')
parser.add_argument('--timeLen', default=5, type=int,
                    help='time length in seconds')
parser.add_argument('--learning-rate', default=0.0007, type=float, metavar='LR',
                    help='learning rate')
parser.add_argument('--weight-decay', default=0.015, type=float,
                    metavar='W', help='weight decay (default: 0.05)',
                    dest='weight_decay')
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
parser.add_argument('--use-data', default='pretrained', type=str,
                    help='use which pretrained model')

# parser.add_argument('--batch-size-pretrain', default=2959, type=int, metavar='N',
#                     help='mini-batch size')
args = parser.parse_args()
print(args)

random.seed(args.randSeed)
np.random.seed(args.randSeed)
torch.manual_seed(args.randSeed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.set_num_threads(8)
args.device = torch.device('cuda')

timeLen = 1
timeStep = 1
fs = 250
channel_norm = False
time_norm = False
data_len = fs * timeLen

n_spatialFilters = args.n_spatialFilters
n_timeFilters = args.n_timeFilters
timeFilterLen = 60
n_channs = 30
multiFact = 2
label_type = 'cls2'

randomInit = False
stratified = []
data_dir = '/mnt/shenxinke/SRT_emotion'
if args.use_data == 'pretrained':
    save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/raw_batch16_timeLen5_tf16_sf16_multiFact2_lr0.000700_wd0.015000_epochs100_randSeed7_accSel_sepVideo_fold10_newPre'
elif args.use_data == 'simseqclr':
    save_dir = '/mnt/shenxinke/SEED/branch_srt/runs_seed/baseline_simseqclr_timeLen5_bs_mask_shift_gaus_scale_pre30_fold10_sepVideo_newPre'

print(save_dir)


class ConvNet_baseNonlinearHead(nn.Module):
    def __init__(self, n_spatialFilters, n_timeFilters, timeFilterLen, n_channs, stratified, multiFact):
        super(ConvNet_baseNonlinearHead, self).__init__()
        self.spatialConv = nn.Conv2d(1, n_spatialFilters, (n_channs, 1))
        self.timeConv = nn.Conv2d(1, n_timeFilters, (1, timeFilterLen), padding=(0, (timeFilterLen-1)//2))
        self.avgpool = nn.AvgPool2d((1, 30))
        self.spatialConv2 = nn.Conv2d(n_timeFilters, n_timeFilters*multiFact, (n_spatialFilters, 1), groups=n_timeFilters)
        self.timeConv2 = nn.Conv2d(n_timeFilters*multiFact, n_timeFilters*multiFact*multiFact, (1, 6), groups=n_timeFilters*multiFact)
        self.n_spatialFilters = n_spatialFilters
        self.n_timeFilters = n_timeFilters
        self.stratified = stratified
    def forward(self, input):
        # print(input.shape)
        if 'initial' in self.stratified:
            input = stratified_layerNorm(input, input.shape[0])

        out = self.spatialConv(input)
        out = out.permute(0,2,1,3)
        out = self.timeConv(out)
        out1 = out.clone()
        out = F.elu(out)
        out = self.avgpool(out)

        if 'middle1' in self.stratified:
            out = stratified_layerNorm(out, out.shape[0])

        out = F.elu(self.spatialConv2(out))
        out = F.elu(self.timeConv2(out))
        # print(out.shape)

        if 'middle2' in self.stratified:
            out = stratified_layerNorm(out, out.shape[0])
        return out, out1


val_vid_inds = np.arange(2,24,3)
# data, label_repeat, n_samples, n_segs = load_srt_raw(data_dir, timeLen, timeStep, fs, channel_norm, time_norm, label_type)
data_train_all, data_val_all, label_repeat_train, label_repeat_val, n_samples_train, n_samples_val, n_segs = load_srt_raw_trainVal(
    data_dir, timeLen, timeStep, fs, channel_norm, label_type, val_vid_inds)
torch.cuda.set_device(args.gpu_index)

print(data_train_all.shape, data_val_all.shape)
print(len(label_repeat_train), len(label_repeat_val))

n_total_train = int(np.sum(n_samples_train))
n_total_val = int(np.sum(n_samples_val))
print('n_total', n_total_train, n_total_val)
print('n_samples', n_samples_train, n_samples_val)
print('n_segs', n_segs)

bn = 1
n_subs = 79
n_folds = 10
n_per = 8
for fold in range(n_folds):
    print('fold', fold)

    model = ConvNet_baseNonlinearHead(n_spatialFilters, n_timeFilters, timeFilterLen, 
                                      n_channs, stratified, multiFact).to(args.device)
    print(model)
    para_num = sum([p.data.nelement() for p in model.parameters()])
    print('Total number of parameters:', para_num)

    if not randomInit:
        with open(os.path.join(save_dir, 'results_pretrain.pkl'), 'rb') as f:
            results_pretrain = pickle.load(f)

        best_pretrain_epoch = int(results_pretrain['best_epoch'][fold])
        checkpoint_name = 'checkpoint_{:04d}.pth.tar'.format(best_pretrain_epoch)
        print('load:', checkpoint_name)
        # print(save_dir)
        checkpoint = torch.load(os.path.join(save_dir, str(fold), checkpoint_name), map_location=args.device)
        state_dict = checkpoint['state_dict']
        
        model.load_state_dict(state_dict, strict=False)

    if fold < n_folds-1:
        val_sub = np.arange(n_per*fold, n_per*(fold+1))
    else:
        val_sub = np.arange(n_per*fold, n_per*(fold+1)-1)
    train_sub = list(set(np.arange(n_subs)) - set(val_sub))
    data_mean = np.mean(np.mean(data_train_all[train_sub, :, :], axis=1), axis=0)
    data_var = np.mean(np.var(data_train_all[train_sub, :, :], axis=1), axis=0)

    for i in range(n_subs):
        data_train_all[i,:,:] = (data_train_all[i,:,:] - data_mean) / np.sqrt(data_var + 1e-5)
        data_val_all[i,:,:] = (data_val_all[i,:,:] - data_mean) / np.sqrt(data_var + 1e-5)


    all_sub = np.arange(n_subs)

    features1_de_train = np.zeros((len(all_sub), n_total_train, n_timeFilters, n_spatialFilters))
    features1_de_val = np.zeros((len(all_sub), n_total_val, n_timeFilters, n_spatialFilters))
    n = 0
    for sub in all_sub:
        data_train = data_train_all[sub, :, :]
        data_val = data_val_all[sub, :, :]
        label_train = np.array(label_repeat_train)
        label_val = np.array(label_repeat_val)
        print(sub)
        # print('data label', data_val.shape, label_val.shape)
        # Prepare data
        valset = EmotionDataset(data_val, label_val, timeLen, timeStep, n_segs, fs)
        val_loader = DataLoader(dataset=valset, batch_size=bn, pin_memory=True, num_workers=8, shuffle=False)

        isFirst = True
        for counter, (x_batch, y_batch) in enumerate(val_loader):
            x_batch = x_batch.to(args.device)
            y_batch = y_batch.to(args.device)
            
            _, out = model(x_batch)
            isFirst = False
            out = out.detach().cpu().numpy()
            
            de = 0.5*np.log(2*np.pi*np.exp(1)*(np.var(out, 3)))

            if (counter + 1) * bn < n_total_val:
                features1_de_val[n, counter * bn: (counter + 1) * bn, :, :] = de
            else:
                features1_de_val[n, counter * bn:, :, :] = de

        trainset = EmotionDataset(data_train, label_train, timeLen, timeStep, n_segs, fs)
        train_loader = DataLoader(dataset=trainset, batch_size=bn, pin_memory=True, num_workers=8, shuffle=False)

        isFirst = True
        for counter, (x_batch, y_batch) in enumerate(train_loader):
            x_batch = x_batch.to(args.device)
            y_batch = y_batch.to(args.device)
            
            _, out = model(x_batch)
            isFirst = False
            out = out.detach().cpu().numpy()
            
            de = 0.5*np.log(2*np.pi*np.exp(1)*(np.var(out, 3)))

            if (counter + 1) * bn < n_total_train:
                features1_de_train[n, counter * bn: (counter + 1) * bn, :, :] = de
            else:
                features1_de_train[n, counter * bn:, :, :] = de
        n = n + 1

    features1_de_train = features1_de_train.reshape(len(all_sub), n_total_train, 256)
    features1_de_val = features1_de_val.reshape(len(all_sub), n_total_val, 256)

    de = {'de_train': features1_de_train, 'de_val': features1_de_val}
    sio.savemat(os.path.join(save_dir, str(fold), 'features1_de_1s_normTrain.mat'), de)

