function dl_gen_ktc(c, proj)
% DL_GEN_KTC  Noise-free training data for the KTC2023 tank.
% For every perturbed tank model (one row of ktc_geoms.csv) the homogeneous
% voltages are solved once, then every phantom of that geometry once:
%   y = (v_phantom - v_water) / scl_g,   scl_g = <vh_rec, v_water> / |vh_rec|^2
% i.e. exactly the voltage scaling applied to the real data in exp3_ktc_real.m,
% so simulated and real differences are in the same (model) units.
% c.simulator chooses the forward model:
%   'ktc'    the KTC2023 organisers' 2D solver (real electrode widths); only the
%            contact impedances vary between geometries (its mesh is fixed)
%   'eidors' the EIDORS model of the paper (ktc_models.m, fine mesh); electrode
%            positions, contact impedances and tank shape vary
% Results are written in chunks to data/dl/ktc_chunks/ and finished chunks are
% skipped when the script is run again.
if ~exist(c.chunk_dir, 'dir'), mkdir(c.chunk_dir); end
cfg = cfg_default(false);
K = ktc_read(fullfile(c.root, cfg.ktc.dir));
[fm_rec, fm_sim] = ktc_models(K, cfg);
ops = ops_build_generic(fm_rec, fullfile(c.root, 'data', 'conf_ops_ktc.mat'));

% ---- information shared with Python (voltage scale of the real data) ----
if ~exist(c.info_file, 'file')
    vh_rec = fwd_solve(mk_image(fm_rec, 1)); vh_rec = vh_rec.meas;
    Uelref = K.Uelref(:);
    scl_real = (vh_rec' * Uelref) / (vh_rec' * vh_rec);
    vh_sim = fwd_solve(mk_image(fm_sim, 1)); vh_sim = vh_sim.meas;
    scl_sim = (vh_rec' * vh_sim) / (vh_rec' * vh_rec);
    fit_res = norm(Uelref - scl_real * vh_rec) / norm(Uelref);
    save(c.info_file, 'vh_rec', 'vh_sim', 'Uelref', 'scl_real', 'scl_sim', 'fit_res', '-v7');
    fprintf('> Real voltage scale %.4g, homogeneous fit residual %.3f\n', scl_real, fit_res);
end

% ---- forward model ----
if strcmp(c.simulator, 'ktc')
    S = dl_ktc_solver(c, K);
    reg = load(fullfile(c.root, 'results', 'exp3_ktc_registration.mat'));
    pts = dl_to_ktc_frame(S.g, S.R, reg.best(2), reg.best(3));   % solver nodes in our frame
    fprintf('> Simulator: KTC2023 organisers'' solver (%d nodes); contact impedances vary\n', size(S.g, 1));
else
    S = [];
    fprintf('> Simulator: EIDORS fine mesh; electrode positions, contact impedances and shape vary\n');
end

% ---- phantom and geometry lists ----
G = readmatrix(c.geom_csv);            % gid, ex, ephi, jitter_1..L (deg), zfac_1..L
Ph = readmatrix(c.phantom_csv);        % id, gid, type, cx, cy, r, asp, rot, nside, a2, p2, a3, p3, q, ds
L = size(K.Inj, 1);
if size(G, 2) ~= 3 + 2 * L
    error('ktc_geoms.csv has %d columns, expected %d for %d electrodes.', size(G, 2), 3 + 2 * L, L);
end
gids = G(:, 1)';
if isempty(S), ec = elem_centres(fm_sim); else, ec = pts; end   % unperturbed: targets move with the tank
nchunk = ceil(numel(gids) / c.groups_per_chunk);
fprintf('> %d phantoms on %d tank geometries, %d chunks\n', numel(unique(Ph(:, 1))), numel(gids), nchunk);

if c.use_parallel && license('test', 'Distrib_Computing_Toolbox')
    delete(gcp('nocreate'));               % fresh workers: no code or data left from earlier runs
    if true
        if isempty(c.n_workers), pool = parpool('Processes'); else, pool = parpool('Processes', c.n_workers); end
    end
    % every worker needs EIDORS and the project folders on its path
    dirs = strsplit(path, pathsep);
    dirs = strjoin(dirs(startsWith(dirs, proj)), pathsep);
    f = parfevalOnAll(pool, @worker_setup, 1, fullfile(proj, 'init_env.m'), dirs);
    ok = fetchOutputs(f);
    if ~all(ok), error('EIDORS could not be loaded on every parallel worker.'); end
    fprintf('> %d parallel workers ready\n', pool.NumWorkers);
    par = true;
else
    fprintf('> Running without parallel workers\n');
    par = false;
end
vh_rec = load(c.info_file, 'vh_rec'); vh_rec = vh_rec.vh_rec;

t_all = tic; n_done = 0;
for ch = 1:nchunk
    fout = fullfile(c.chunk_dir, sprintf('chunk_%04d.mat', ch));
    if exist(fout, 'file'), fprintf('  chunk %d/%d exists, skipped\n', ch, nchunk); continue; end
    gsel = gids((ch - 1) * c.groups_per_chunk + 1:min(ch * c.groups_per_chunk, end));
    Ych = {}; idch = []; gch = [];
    for g = gsel
        grow = G(G(:, 1) == g, :);
        if isempty(S)
            fm = dl_perturb_model(fm_sim, grow, L); z = [];
            v0 = fwd_solve(mk_image(fm, 1)); v0 = v0.meas;
        else
            fm = S.P; z = dl_ktc_electrode(S.solver, S.z0 .* grow(4 + L:3 + 2 * L)');
            v0 = dl_ktc_forward(fm, ones(size(S.g, 1), 1), z);
        end
        scl_g = (vh_rec' * v0) / (vh_rec' * vh_rec);
        rows = Ph(Ph(:, 2) == g, :);
        ids = unique(rows(:, 1))';
        Yg = zeros(numel(v0), numel(ids), 'single');
        tg_list = cell(1, numel(ids));
        for i = 1:numel(ids), tg_list{i} = rows(rows(:, 1) == ids(i) & rows(:, 3) >= 0, 3:end); end
        if par
            parfor i = 1:numel(ids)
                Yg(:, i) = single(solve_one(fm, z, ec, tg_list{i}, v0, scl_g));
            end
        else
            for i = 1:numel(ids)
                Yg(:, i) = single(solve_one(fm, z, ec, tg_list{i}, v0, scl_g));
            end
        end
        Ych{end + 1} = Yg; idch = [idch, ids]; gch = [gch, g * ones(1, numel(ids))]; %#ok<AGROW>
        n_done = n_done + numel(ids);
    end
    Y = cat(2, Ych{:}); ids = idch; gid = gch; %#ok<NASGU>
    save(fout, 'Y', 'ids', 'gid', '-v7');
    el = toc(t_all);
    fprintf('  chunk %d/%d saved (%d phantoms this run, %.2f s each, %.1f min so far)\n', ...
        ch, nchunk, n_done, el / max(n_done, 1), el / 60);
    eidors_cache('clear_all');
    if par, wait(parfevalOnAll(gcp, @() eidors_cache('clear_all'), 0)); end
end
fprintf('> Done: data in %s\n', c.chunk_dir);
end

function y = solve_one(fm, z, ec, tg, v0, scl_g)
if isempty(z)                               % EIDORS: conductivity per element
    img = mk_image(fm, 1);
    img.elem_data = dl_phantom_sigma(ec, tg);
    v = fwd_solve(img); v = v.meas;
else                                        % KTC solver: conductivity per node; z = electrode matrix
    v = dl_ktc_forward(fm, dl_phantom_sigma(ec, tg), z);
end
y = (v - v0) / scl_g;
end

function ec = elem_centres(fm)
n = fm.nodes; e = fm.elems;
ec = zeros(size(e, 1), size(n, 2));
for k = 1:size(e, 2), ec = ec + n(e(:, k), :); end
ec = ec / size(e, 2);
end

function ok = worker_setup(init, dirs)
evalc('run(init)');               % EIDORS startup on the worker (output suppressed)
addpath(dirs);
ok = exist('fwd_solve', 'file') > 0;
end
