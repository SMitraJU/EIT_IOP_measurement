function s = dl_phantom_sigma(ec, tg)
% DL_PHANTOM_SIGMA  Element conductivities (background 1) for one phantom.
% Targets run through the full height of the tank (as in the KTC2023 tank).
% tg rows: [type cx cy r asp rot nside a2 p2 a3 p3 q ds]
%   type 0  smooth blob   rho <= r (1 + a2 cos(2 phi - p2) + a3 cos(3 phi - p3))
%   type 1  polygon       regular nside-gon with circumradius r
%   type 2  ring          q r <= rho <= r
% (rho, phi) are polar coordinates in the target's frame: rotated by rot and
% stretched by sqrt(asp) along its first axis. The same rule is used in
% python_dl/dl_common.py (shape_mask) for the pixel ground truth.
s = ones(size(ec, 1), 1);
for k = 1:size(tg, 1)
    t = tg(k, :);
    s(shape_mask(ec(:, 1), ec(:, 2), t)) = 1 + t(13);
end
end

function m = shape_mask(x, y, t)
dx = x - t(2); dy = y - t(3); rot = t(6); a = sqrt(t(5));
u = (dx * cos(rot) + dy * sin(rot)) / a;
v = (-dx * sin(rot) + dy * cos(rot)) * a;
rho = sqrt(u.^2 + v.^2); phi = atan2(v, u);
r = t(4);
switch t(1)
    case 0
        R = r * (1 + t(8) * cos(2 * phi - t(9)) + t(10) * cos(3 * phi - t(11)));
        m = rho <= R;
    case 1
        n = t(7);
        R = r * cos(pi / n) ./ cos(mod(phi, 2 * pi / n) - pi / n);
        m = rho <= R;
    case 2
        m = rho <= r & rho >= t(12) * r;
    otherwise
        m = false(size(x));
end
end
