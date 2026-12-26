function D = gen_ktc_sim_fwd(cfg, root, K, fm_rec, ops, C, sigma_m, best, cache_file)
% GEN_KTC_SIM_FWD  Simulated calibration phantoms for the KTC2023 tank, solved with
% the KTC2023 organisers' own forward model (2D complete electrode model on their
% dense mesh, real electrode widths; dl/dl_ktc_solver.m).
%
% The phantoms are the same as in gen_dataset.m / sim_sample.m (same random
% draws for the same seed: 1-3 full-height cylindrical inclusions, radius and
% contrast from cfg), only the forward model differs. The EIDORS model used
% before gave voltage changes about 13 times weaker than the real tank, so the
% noise estimated from the real data swamped the simulated signal.
%
% Voltages are mapped to model units exactly as the real data in exp3_ktc_real.m:
%   y = (v_phantom - v_water) / scl,  scl = <vh_rec, v_water> / |vh_rec|^2
% and white noise of s.d. sigma_m (estimated from the real data) is added.
%   D.Y, D.Yc, D.XT, D.T, D.tg, D.N, D.n, D.seed, D.sigma_m, D.desc as gen_dataset.m,
%   plus D.fit_rec / D.fit_sim: relative residual of fitting the real water
%   measurement with the reconstruction model / with this forward model.
N = cfg.ktc.N_sim; seed = cfg.seed + 500;
if nargin >= 9 && exist(cache_file, 'file')
    S0 = load(cache_file, 'D');
    if S0.D.N == N && S0.D.seed == seed && abs(S0.D.sigma_m - sigma_m) <= 1e-12 * max(sigma_m, 1)
        D = S0.D; fprintf('> Loaded dataset %s\n', cache_file); return;
    end
end
c.ktc_codes = fullfile(root, 'data', 'ktc_download', 'Codes_Matlab');
S = dl_ktc_solver(c, K);
pts = dl_to_ktc_frame(S.g, S.R, best(2), best(3));      % solver nodes in our (unit-disk) frame
z = dl_ktc_electrode(S.solver, S.z0);
v0 = S.v0;

% ---- voltage scale and fit to the real water measurement ----
vh_rec = fwd_solve(mk_image(fm_rec, 1)); vh_rec = vh_rec.meas;
Uref = K.Uelref(:);
scl = (vh_rec' * v0) / (vh_rec' * vh_rec);
D.fit_rec = norm(Uref - (vh_rec' * Uref) / (vh_rec' * vh_rec) * vh_rec) / norm(Uref);
D.fit_sim = norm(Uref - (v0' * Uref) / (v0' * v0) * v0) / norm(Uref);
fprintf('> Water-data fit residual: reconstruction model %.1f%%, organisers'' forward model %.1f%%\n', ...
    100 * D.fit_rec, 100 * D.fit_sim);

% ---- phantoms: same random draws as sim_sample.m ----
cs = cfg; cs.contrast_pos = cfg.ktc.contrast_pos; cs.contrast_neg = cfg.ktc.contrast_neg;
rs = RandStream('mt19937ar', 'Seed', seed);
rn = RandStream('mt19937ar', 'Seed', seed + 1);
M = numel(v0); P = size(C, 1);
D.Yc = zeros(M, N); D.XT = zeros(P, N); D.tg = cell(1, N);
t0 = tic;
for i = 1:N
    tg = draw_targets(cs, rs);
    sg = ones(size(pts, 1), 1); xt = zeros(P, 1);
    for k = 1:size(tg, 1)
        sg((pts(:, 1) - tg(k, 1)).^2 + (pts(:, 2) - tg(k, 2)).^2 <= tg(k, 3)^2) = 1 + tg(k, 4);
        xt((C(:, 1) - tg(k, 1)).^2 + (C(:, 2) - tg(k, 2)).^2 <= tg(k, 3)^2) = tg(k, 4);
    end
    D.Yc(:, i) = (dl_ktc_forward(S.P, sg, z) - v0) / scl;
    D.XT(:, i) = xt; D.tg{i} = tg;
    if mod(i, 50) == 0, fprintf('   %d/%d phantoms (%.0fs)\n', i, N, toc(t0)); end
end
D.Y = D.Yc + sigma_m * randn(rn, M, N);
D.T = D.XT ~= 0;
keep = any(D.T, 1);
if any(~keep), fprintf('   dropped %d phantoms whose inclusions cover no pixel centre\n', sum(~keep)); end
D.Y = D.Y(:, keep); D.Yc = D.Yc(:, keep); D.XT = D.XT(:, keep);
D.T = D.T(:, keep); D.tg = D.tg(keep);
D.N = N; D.n = sum(keep); D.seed = seed; D.sigma_m = sigma_m;
D.desc = 'KTC geometry, KTC2023 organisers'' forward model';
% realism: relative size of the simulated and real voltage changes
fprintf('> Median relative voltage change: simulated %.2f%% (real data: see exp3 output)\n', ...
    100 * median(sqrt(sum(D.Yc.^2, 1))) / norm(v0 / scl));
if nargin >= 9
    save(cache_file, 'D', '-v7.3');
end
end

function tg = draw_targets(cfg, rs)
% identical draws to sim_sample.m
K = randi(rs, cfg.n_incl_max);
tg = zeros(0, 4);
tries = 0;
while size(tg, 1) < K && tries < 500
    tries = tries + 1;
    r = cfg.r_range(1) + diff(cfg.r_range) * rand(rs);
    rho = (cfg.max_rad - r) * sqrt(rand(rs)); th = 2 * pi * rand(rs);
    c = [rho * cos(th), rho * sin(th)];
    if ~isempty(tg) && any(sqrt(sum((tg(:, 1:2) - c).^2, 2)) < tg(:, 3) + r + 0.05), continue; end
    if rand(rs) < cfg.p_negative
        ds = cfg.contrast_neg(1) + diff(cfg.contrast_neg) * rand(rs);
    else
        ds = cfg.contrast_pos(1) + diff(cfg.contrast_pos) * rand(rs);
    end
    tg(end + 1, :) = [c, r, ds]; %#ok<AGROW>
end
end
