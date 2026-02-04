clear;
load('E:\Data\Emotion\SRT_emotion\data_all_prepared_noFilter.mat')
load runs_srt\cls2\pretrained\features1_de_1s_lds_fold10_pre100_lr0.000500_wd0.025000_hidden30_chnNorm_accSel_normTrain_decay0.990_play_order_no_all\pretrain_weights
load E:\Data\Emotion\SRT_emotion\EEG_label

data_all_prepared = data_all_prepared([1:36, 38:80], :, :, :);

fs = 250;
f = fs*(0:250)/(fs*2);
sp_all = zeros(94, 28, 79, 30);
count = 1;
for sub = 1:79
    disp(sub)
    for trial = 1:28
        
        for chn = 1: 30
            tmp = squeeze(data_all_prepared(sub,trial,chn,:));

            sp = zeros(29, fs*2);
            for i = 1:29
                sp(i, :) = abs(fft(tmp(fs*(i-1)+1: fs*(i+1))))';
            end
            sp_mean = mean(sp);

            sp_all(:, trial, count, chn) = sp_mean(1: 94);
        end
        
%         tmp = squeeze(data_all_prepared(sub,trial,25,:));
%         
%         sp = zeros(30, fs);
%         for i = 1: 30
%             sp(i, :) = abs(fft(tmp(fs*(i-1)+1: fs*i)))';
%         end
%         sp_mean = mean(sp);
%         
%         sp_all(:, trial, sub, 2) = sp_mean(1: 47);
%         
%         tmp = squeeze(data_all_prepared(sub,trial,28,:));
%         
%         sp = zeros(30, fs);
%         for i = 1: 30
%             sp(i, :) = abs(fft(tmp(fs*(i-1)+1: fs*i)))';
%         end
%         sp_mean = mean(sp);
%         
%         sp_all(:, trial, sub, 3) = sp_mean(1: 47);
    end
    count = count + 1;
end



sp_grandMean_neg = mean(reshape(sp_all(:,1:12,:,:), 94, 12*79, 30), 2);
% sp_2 = mean(reshape(sp_all(:,1:12,:,2), 47, 12*80), 2);
% sp_3 = mean(reshape(sp_all(:,1:12,:,3), 47, 12*80), 2);
figure;
for i = 17:30
    plot(f(1:94), sp_grandMean_neg(:, 1, i));
    hold on;
end
legend(EEG_label(17:30))
% ylim([0,265])

sp_grandMean_pos = mean(reshape(sp_all(:,17:28,:,:), 94, 12*79, 30), 2);
% sp_2 = mean(reshape(sp_all(:,1:12,:,2), 47, 12*80), 2);
% sp_3 = mean(reshape(sp_all(:,1:12,:,3), 47, 12*80), 2);
figure;
for i = 17:30
    plot(f(1:94), sp_grandMean_pos(:, 1, i));
    hold on;
end
legend(EEG_label(17:30))
% ylim([0,265])

sp_diff = sp_grandMean_pos - sp_grandMean_neg;
figure;
for i = 17:30
    plot(f(1:94), sp_diff(:, 1, i));
    hold on;
end
legend(EEG_label(17:30))


figure; boxplot([reshape(sp_all(1,1:12,:,26), 12*79, 1), reshape(sp_all(1,17:28,:,26), 12*79, 1)])
[h, p, ci, stats] = ttest2(reshape(sp_all(1,1:12,:,26), 12*79, 1), reshape(sp_all(1,17:28,:,26), 12*79, 1));

for sub = 1: 10
    figure;
    subplot(2,1,1)
    sp_1 = mean(reshape(sp_all(:,1:12,sub,1), 47, 12), 2);
    sp_2 = mean(reshape(sp_all(:,1:12,sub,2), 47, 12), 2);

    plot(f(1:47), sp_1);
    hold on; plot(f(1:47), sp_2);
    legend('25', '28')

    subplot(2,1,2)
    sp_1 = mean(reshape(sp_all(:,17:28,sub,1), 47, 12), 2);
    sp_2 = mean(reshape(sp_all(:,17:28,sub,2), 47, 12), 2);

    plot(f(1:47), sp_1);
    hold on; plot(f(1:47), sp_2);
    legend('25', '28')
end



data_spatial2 = zeros(79, 28, 16, 7500);
for sub = 1: 79
    for trial = 1: 28
        data_spatial2(sub, trial, :, :) = spatial_weights * squeeze(data_all_prepared(sub, trial, :, :));
    end
end

sp_all_spatial2 = zeros(94, 28, 79, 16);
for sub = 1: 79
    disp(sub)
    for trial = 1:28
        for chn = 1: 16
            tmp = squeeze(data_spatial2(sub,trial,chn,:));

            sp = zeros(29, fs*2);
            for i = 1: 29
                sp(i, :) = abs(fft(tmp(fs*(i-1)+1: fs*(i+1))))';
            end
            sp_mean = mean(sp);

            sp_all_spatial2(:, trial, sub, chn) = sp_mean(1: 94);
        end
    end
end


sp_grandMean_neg_spatial = mean(reshape(sp_all_spatial2(:,1:12,:,:), 94, 12*79, 16), 2);
figure;
for i = 1: 16
    plot(f(1:94), sp_grandMean_neg_spatial(:, 1, i));
    hold on;
end
legend({'1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16'})
% ylim([0,265])

sp_grandMean_pos_spatial = mean(reshape(sp_all_spatial2(:,17:28,:,:), 94, 12*79, 16), 2);
% sp_2 = mean(reshape(sp_all(:,1:12,:,2), 47, 12*80), 2);
% sp_3 = mean(reshape(sp_all(:,1:12,:,3), 47, 12*80), 2);
figure;
for i = 1:16
    plot(f(1:94), sp_grandMean_pos_spatial(:, 1, i));
    hold on;
end
legend({'1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16'})

sp_diff = sp_grandMean_pos_spatial - sp_grandMean_neg_spatial;
figure;
for i = 1:16
    plot(f(1:94), sp_diff(:, 1, i));
    hold on;
end
legend({'1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16'})
