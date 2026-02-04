main_cnn_srt.py是对比学习的主文件。

load_data.py是加载数据的文件，数据应在加载进来之后被reshape为 (n_subjects, n_timeSamples, n_channels) 的大小，n_samples在这里可以定义成试次数。label_repeat是每个样本对应的类别。

io_utils.py定义了对比学习中如何采样。

simCLR.py定义了对比学习如何训练。
