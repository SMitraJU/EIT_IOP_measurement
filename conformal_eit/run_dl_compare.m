% run_dl_compare.m  -  Which forward model reproduces the real KTC2023 data best?
% Simulates every real phantom from its ground truth with the paper's EIDORS
% model and with the KTC2023 organisers' solver, and compares with the
% measurements. Takes a few minutes.   Run:  run('conformal_eit/run_dl_compare.m')
clear; close all;
here = fileparts(mfilename('fullpath'));
proj = fileparts(here);
cd(proj);
run(fullfile(proj, 'init_env.m'));
addpath(fullfile(here, 'conformal'), fullfile(here, 'recon'), fullfile(here, 'sim'), ...
    fullfile(here, 'real'), fullfile(here, 'experiments'), fullfile(here, 'dl'));
c = dl_cfg(here);
if ~exist(c.out_dir, 'dir'), mkdir(c.out_dir); end
dl_compare_simulators(c);
