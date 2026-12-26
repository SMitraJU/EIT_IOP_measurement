function c = dl_cfg(here)
% DL_CFG  Settings of the deep-learning data generation (MATLAB side).
% The phantoms and the model perturbations themselves are drawn in Python
% (python_dl/make_dl_phantoms.py) and read from CSV, so that MATLAB and
% Python use exactly the same phantoms.
c.root        = here;                                   % .../conformal_eit
c.out_dir     = fullfile(here, 'data', 'dl');
c.phantom_csv = fullfile(c.out_dir, 'ktc_phantoms.csv');
c.geom_csv    = fullfile(c.out_dir, 'ktc_geoms.csv');
c.chunk_dir   = fullfile(c.out_dir, 'ktc_chunks');
c.info_file   = fullfile(c.out_dir, 'ktc_model_info.mat');
c.ktc_codes   = fullfile(here, 'data', 'ktc_download', 'Codes_Matlab');
c.simulator   = 'ktc';         % 'ktc' (organisers' solver) or 'eidors' (paper's model)
c.groups_per_chunk = 5;        % geometries saved together in one chunk file
c.use_parallel = true;         % parfor over the phantoms of one geometry
c.n_workers    = [];           % [] = MATLAB default (one per physical core)
end
