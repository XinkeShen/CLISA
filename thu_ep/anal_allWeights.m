sp_all = zeros(16, 60);
for i = 1: 16
    sp_all(i, :) = abs(fft(time_weights(i,end:-1:1)));
end
sp_all = sp_all(:, 1:12);
[M, I] = max(sp_all, [], 2);
f = f(1:10);
counts = [9,2,3,1,0,1,0,0,0,0];

h = figure('Renderer', 'painters', 'Position', [10 10 2000 800]); 
bar(f, counts, 0.4, 'FaceColor', [237,157,144]/255, 'EdgeColor', 'none')
xticks([0,4.2,8.3,12.5,16.7,20.8,25.0,29.2,33.3,37.5])
set(gca, 'xTickLabel', num2str(get(gca, 'xTick')', '%.1f'))
xlabel('Freqeuncy (Hz)', 'FontSize', 36)
ylabel('Peak counts', 'FontSize', 36)
ax=gca;
ax.XAxis.FontSize = 34;
ax.YAxis.FontSize = 34;
ax.XAxis.FontName = 'Helvetica';
ax.YAxis.FontName = 'Helvetica';
exportgraphics(h, 'figures_v2/peak_distr.png','Resolution',720)

figure; plot(f(1:12), sum(sp_all))


