function xy = dl_to_ktc_frame(g, R, ang_deg, flip)
% DL_TO_KTC_FRAME  Map the KTC solver's node coordinates (metres, their image
% frame) into the reconstruction frame of this project (unit disk), i.e. the
% inverse of the registration found in exp3_ktc_real.m (gt_to_pixels rotates
% the reconstruction frame by ang_deg after an optional mirror).
x = g(:, 1) / R; y = g(:, 2) / R;
a = -ang_deg * pi / 180;
xr = cos(a) * x - sin(a) * y; yr = sin(a) * x + cos(a) * y;
if flip, xr = -xr; end
xy = [xr, yr];
end
