function dl_compare_simulators(c)
% DL_COMPARE_SIMULATORS  Which simulator reproduces the real KTC2023 data?
% Each of the real phantoms is simulated from its own ground-truth image with
%   (a) the EIDORS model used in the paper (ktc_models.m, fine mesh), and
%   (b) the KTC2023 organisers' solver (2D, real electrode widths),
% and compared with the measured difference data: amplitude ratio
% |y_sim| / |y_real| and correlation of the data vectors and of the GREIT images.
% Resistive targets are given conductivity 0.05 and conductive ones 10 (x water).
% Writes results/dl_simulator_check.csv and data/dl/ktc_sim_compare.mat.
cfg = cfg_default(false);
K = ktc_read(fullfile(c.root, cfg.ktc.dir));
[fm_rec, fm_sim] = ktc_models(K, cfg);
ops = ops_build_generic(fm_rec, fullfile(c.root, 'data', 'conf_ops_ktc.mat'));
reg = load(fullfile(c.root, 'results', 'exp3_ktc_registration.mat'));
ang = reg.best(2); flip = reg.best(3); ev = reg.ev;
vh_rec = fwd_solve(mk_image(fm_rec, 1)); vh_rec = vh_rec.meas;
nrm = @(v) (vh_rec' * v) / (vh_rec' * vh_rec);
sig_of = [1, 0.05, 10];                       % label 0 water, 1 resistive, 2 conductive

% ---- (a) EIDORS ----
ec = zeros(size(fm_sim.elems, 1), 2);
for k = 1:size(fm_sim.elems, 2), ec = ec + fm_sim.nodes(fm_sim.elems(:, k), 1:2); end
ec = ec / size(fm_sim.elems, 2);
v0e = fwd_solve(mk_image(fm_sim, 1)); v0e = v0e.meas; se = nrm(v0e);
% ---- (b) KTC solver ----
S = dl_ktc_solver(c, K); sk = nrm(S.v0);
sr = nrm(K.Uelref(:));
fprintf('> homogeneous fit residual vs real water data: EIDORS %.3f, KTC solver %.3f\n', ...
    norm(K.Uelref(:) / sr - v0e / se) / norm(K.Uelref(:) / sr), ...
    norm(K.Uelref(:) / sr - S.v0 / sk) / norm(K.Uelref(:) / sr));

n = numel(ev); Yr = zeros(ops.M, n); Ye = Yr; Yk = Yr; te = zeros(1, n); tk = te;
for j = 1:n
    G = K.gt{ev(j)};
    Yr(:, j) = (K.Uel(:, ev(j)) - K.Uelref(:)) / sr;
    lab = sample_labels(G, ec, ang, flip);
    img = mk_image(fm_sim, 1); img.elem_data = sig_of(lab + 1)';
    t0 = tic; v = fwd_solve(img); te(j) = toc(t0);
    Ye(:, j) = (v.meas - v0e) / se;
    labk = sample_labels(G, dl_to_ktc_frame(S.g, S.R, ang, flip), ang, flip);
    t0 = tic; u = S.solver.SolveForward(sig_of(labk + 1)', S.z0); tk(j) = toc(t0);
    Yk(:, j) = (u - S.v0) / sk;
end
amp = @(Ys) vecnorm(Ys) ./ vecnorm(Yr);
cc = @(A, B) sum(A .* B) ./ (vecnorm(A) .* vecnorm(B));
T = table(K.name(ev)', amp(Ye)', cc(Ye, Yr)', cc(ops.R * Ye, ops.R * Yr)', ...
    amp(Yk)', cc(Yk, Yr)', cc(ops.R * Yk, ops.R * Yr)', 'VariableNames', ...
    {'phantom', 'eidors_amp', 'eidors_corr', 'eidors_img_corr', 'ktc_amp', 'ktc_corr', 'ktc_img_corr'});
disp(T);
fprintf('\nMedians        amplitude ratio   data corr   image corr   s per solve\n');
fprintf('EIDORS model   %10.3f      %8.3f    %8.3f    %8.3f\n', median(T.eidors_amp), median(T.eidors_corr), median(T.eidors_img_corr), median(te));
fprintf('KTC solver     %10.3f      %8.3f    %8.3f    %8.3f\n', median(T.ktc_amp), median(T.ktc_corr), median(T.ktc_img_corr), median(tk));
writetable(T, fullfile(c.root, 'results', 'dl_simulator_check.csv'));
save(fullfile(c.out_dir, 'ktc_sim_compare.mat'), 'Yr', 'Ye', 'Yk', 'ev', '-v7');
end

function lab = sample_labels(G, xy, ang, flip)
% label of the ground-truth image at points xy of the reconstruction frame
% (same mapping as gt_to_pixels.m, but returning the label 0/1/2)
x = xy(:, 1); y = xy(:, 2);
if flip, x = -x; end
a = ang * pi / 180;
xr = cos(a) * x - sin(a) * y; yr = sin(a) * x + cos(a) * y;
[nr, nc] = size(G);
col = min(max(round((xr + 1) / 2 * (nc - 1)) + 1, 1), nc);
row = min(max(round((1 - yr) / 2 * (nr - 1)) + 1, 1), nr);
lab = G(sub2ind([nr nc], row, col));
lab(lab < 0 | lab > 2) = 0;
end
