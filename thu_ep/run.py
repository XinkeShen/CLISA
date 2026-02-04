import os

# for timeLen in [3, 10, 15, 20]:
# for timeLen in [5]:
#     os.system('python main_cnn_srt.py --timeLen %d --epochs-pretrain 30 --max-tol-pretrain 10 --gpu-index 6' % timeLen)

# for val_fold in [0,1,2]:
#     print('val fold %d' % val_fold)
#     os.system('python main_cnn_srt_pretrainSubNumber.py --val-fold %d --gpu-index 5' % val_fold)

# for val_fold in [3,4,5]:
#     print('val fold %d' % val_fold)
#     os.system('python main_cnn_srt_pretrainSubNumber.py --val-fold %d --gpu-index 4' % val_fold)

# for val_fold in [1,2,3]:
#     print('val fold %d' % val_fold)
#     os.system('python main_cnn_srt_pretrainSubNumber.py --val-fold %d --gpu-index 6 --batch-size-pretrain 28' % val_fold)

# for trainNum_fold in [0,1,2,3,4,5]:
#     print('trainNum_fold %d' % trainNum_fold)
#     os.system('python main_cnn_srt_pretrainSubNumber_v2.py --trainNum-fold %d --gpu-index 6 --batch-size-pretrain 24' % trainNum_fold)

# for trainNum_fold in [5]:
#     print('trainNum_fold %d' % trainNum_fold)
#     os.system('python main_cnn_srt_pretrainSubNumber_v2.py --trainNum-fold %d --gpu-index 4 --batch-size-pretrain 24' % trainNum_fold)

# for randSeed in range(5,6):
#     print('randSeed %d' % randSeed)
#     os.system('python main_cnn_srt.py --randSeed %d --gpu-index 4' % randSeed)


for val_fold in range(5):
    print('val fold %d' % val_fold)
    os.system('python main_cnn_srt_pretrainSubNumber.py --val-fold %d --gpu-index 4 --randSeed 1' % val_fold)