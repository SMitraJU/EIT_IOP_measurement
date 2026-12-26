function fm = dl_perturb_model(fm, g, L)
% DL_PERTURB_MODEL  One random tank geometry (a row of ktc_geoms.csv):
%   g = [gid, ex, ephi, jitter_1..jitter_L (deg), zfac_1..zfac_L]
% - every electrode moved along the boundary by its own angle jitter_e
%   (as for model-error level 2, but different for every geometry);
% - contact impedance of electrode e multiplied by zfac_e;
% - the tank made slightly elliptical: stretched by (1+ex) along the
%   direction ephi and by 1/(1+ex) across it (area preserved).
ex = g(2); ephi = g(3); jit = g(4:3 + L); zf = g(4 + L:3 + 2 * L);
for e = 1:L
    nd = fm.electrode(e).nodes;
    d = jit(e) * pi / 180;
    xy = fm.nodes(nd, 1:2);
    fm.nodes(nd, 1:2) = xy * [cos(d) sin(d); -sin(d) cos(d)];
    fm.electrode(e).z_contact = fm.electrode(e).z_contact * zf(e);
end
if ex ~= 0
    Rm = [cos(ephi) -sin(ephi); sin(ephi) cos(ephi)];
    S = diag([1 + ex, 1 / (1 + ex)]);
    fm.nodes(:, 1:2) = fm.nodes(:, 1:2) * (Rm * S * Rm')';
end
end
