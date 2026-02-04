clear; close all
load runs_srt\cls2\pretrained\features1_de_1s_lds_fold10_pre100_lr0.000500_wd0.025000_hidden30_chnNorm_accSel_normTrain_decay0.990_play_order_no_all\attrs.mat
n_subs = 79;
attrs = cell(1,2);
attrs{1,1} = attrs_pos;
attrs{1,2} = attrs_neg;
attrs_inds = zeros(256,2);
attrs_sorted = zeros(256,2);
for i = 1: 2
    attrs_now = attrs{1,i};
    n_samples_all = size(attrs_now, 1) / n_subs;
    attrs_mean = zeros(n_subs, 256);
    for sub = 1: n_subs
        attrs_mean(sub, :) = mean(attrs_now(n_samples_all * (sub - 1) + 1: n_samples_all * sub, :));
    end
    
%     corr_mat = corr(attrs_mean');
%     figure; imagesc(corr_mat); colorbar;
    
    
    attrs_grandMean = mean(attrs_mean);
    [attrs_sorted(:, i), attrs_inds(:, i)] = sort(attrs_grandMean);
    attrs_sorted(:, i) = attrs_sorted(end:-1:1, i);
    attrs_inds(:, i) = attrs_inds(end:-1:1, i);
    h = figure('Renderer', 'painters', 'Position', [10 10 1500 800]); 
    bar(1:100, attrs_sorted(1:100, i), 0.65, 'FaceColor', [237,157,144]/255, 'EdgeColor', 'none');
    
    ylabel('Feature importance', 'FontSize', 36)
    ax=gca;
    ax.XAxis.FontSize = 34;
    ax.YAxis.FontSize = 34;
    ax.XAxis.FontName = 'Helvetica';
    ax.YAxis.FontName = 'Helvetica';
%     exportgraphics(h, 'figures_v2/importance_positive.png','Resolution',720)
end
xlabel('Feature index (sorted)', 'FontSize', 36)
% exportgraphics(h, 'figures_v2/importance_negative.png','Resolution',720)

time_ind = zeros(256, 2);
spatial_ind = zeros(256, 2);
for i = 1: 2
    for j = 1: 256
        ind = attrs_inds(j, i);
        time_ind(j, i) = ceil(ind / 16);
        spatial_ind(j, i) = ind - floor(ind / 16) * 16;
        if spatial_ind(j, i) == 0
            spatial_ind(j, i) = 16;
        end
    end
end


load runs_srt\cls2\pretrained\noFilter\pretrain_weights
f = 250*(0:(60/2))/60;

for i = 1: 16
    sp = abs(fft(time_weights(i,end:-1:1)));
    h = figure('Renderer', 'painters', 'Position', [60 60 1200 300]); 
    subplot(1,3,1); plot(1:60, time_weights(i,:), 'linewidth', 3, 'color', 'k'); xlabel('ms', 'FontSize', 26)
    ax=gca; ax.XAxis.FontSize = 24; ax.YAxis.FontSize = 24;
    subplot(1,3,2); plot(f(1:12), sp(1:12), 'linewidth', 3, 'color', 'k'); xlabel('Hz', 'FontSize', 26)
    ax=gca; ax.XAxis.FontSize = 24; ax.YAxis.FontSize = 24;
    subplot(1,3,3); plot(f(1:12), log(sp(1:12)), 'linewidth', 3, 'color', 'k'); xlabel('log(|H|)/Hz', 'FontSize', 26)
    ax=gca; ax.XAxis.FontSize = 24; ax.YAxis.FontSize = 24;
%     exportgraphics(h, sprintf('figures_v2/time_weights_%d.png', i),'Resolution',720)
end

sp = abs(fft(time_weights(11,end:-1:1)));
h = figure('Renderer', 'painters', 'Position', [60 60 1200 300]); 
subplot(1,2,1); plot(1:60, time_weights(11,:), 'linewidth', 3, 'color', 'k'); xlabel('ms', 'FontSize', 26)
ax=gca; ax.XAxis.FontSize = 24; ax.YAxis.FontSize = 24;
subplot(1,2,2); plot(f(1:12), sp(1:12), 'linewidth', 3, 'color', 'k'); xlabel('Hz', 'FontSize', 26)
ax=gca; ax.XAxis.FontSize = 24; ax.YAxis.FontSize = 24;

sp = abs(fft(time_weights(8,end:-1:1)));
h = figure('Renderer', 'painters', 'Position', [60 60 1200 300]); 
subplot(1,2,1); plot(1:60, time_weights(8,:), 'linewidth', 3, 'color', 'k'); xlabel('ms', 'FontSize', 26)
ax=gca; ax.XAxis.FontSize = 24; ax.YAxis.FontSize = 24;
subplot(1,2,2); plot(f(1:12), sp(1:12), 'linewidth', 3, 'color', 'k'); xlabel('Hz', 'FontSize', 26)
ax=gca; ax.XAxis.FontSize = 24; ax.YAxis.FontSize = 24;

load E:\Data\Emotion\SRT_emotion\EEG_label
chn_names = EEG_label;
layout_file = 'E:\Program Files\MATLAB\R2018b\toolbox\fieldtrip-20181114\template\layout\biosemi32_mixedEmotion.lay';

for i = 1: 16
    h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
    U_topoplot_new(spatial_weights(i, :)', layout_file, chn_names)
    c = colorbar(); c.FontSize=16;
%     exportgraphics(h, sprintf('figures_v2/spatial_weights_%d.png', i),'Resolution',720)
end

h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
U_topoplot_new(spatial_weights(15, :)', layout_file, chn_names)
c = colorbar(); c.FontSize=16;
h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
U_topoplot_new(spatial_weights(3, :)', layout_file, chn_names)
c = colorbar(); c.FontSize=16;

h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
U_topoplot_new(spatial_weights(13, :)', layout_file, chn_names)
c = colorbar(); c.FontSize=16;
h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
U_topoplot_new(spatial_weights(11, :)', layout_file, chn_names)
c = colorbar(); c.FontSize=16;

% figure; plot(time_weights(11,:))
% figure; plot(time_weights(10,:))
% figure; plot(time_weights(16,:))
% figure; plot(time_weights(12,:))
% h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
% U_topoplot_new(spatial_weights(4, :)', layout_file, chn_names)
% h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
% U_topoplot_new(spatial_weights(16, :)', layout_file, chn_names)
% h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
% U_topoplot_new(spatial_weights(6, :)', layout_file, chn_names)
% h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
% U_topoplot_new(spatial_weights(3, :)', layout_file, chn_names)
% h = figure('Renderer', 'painters', 'Position', [10 10 400 300]);
% U_topoplot_new(spatial_weights(2, :)', layout_file, chn_names)


load E:\Data\Emotion\SEED\chn_names
layout_file = 'quickcap64.mat';
h = figure('Renderer', 'painters', 'Position', [10 10 1800 1600]);
for i = 1: 16
    subplot(4,4,i)
    U_topoplot_new(spatial_weights(i, :)', layout_file, chn_names)
    c = colorbar(); c.FontSize=16;
end

f = 200*(0:(48/2))/48;
h = figure('Renderer', 'painters', 'Position', [30 30 1200 1600]); 
for i = 1: 16
    subplot(16,2,(i-1)*2+1); plot(1:48, time_weights(i,:), 'linewidth', 1.5, 'color', 'k'); xlabel('ms')
    sp = abs(fft(time_weights(i,end:-1:1)));
    subplot(16,2,i*2); plot(f(1:12), sp(1:12), 'linewidth', 1.5, 'color', 'k'); xlabel('Hz')
end