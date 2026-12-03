%% ANALYZE_KNEE_PAIR.m
% Run on a computer (or MATLAB Online) after logging with LOG_KNEE_SENSOR.m
% on both phones. Syncs the two logs, computes knee flexion angle from the
% thigh and shank phones, extracts per-stride gait features, and compares
% them to PLACEHOLDER "safe zones".
%
% Needs: Signal Processing Toolbox (findpeaks).

clear; clc; close all;

%% ---------- SETTINGS ----------
thighFile = "S01_walk01_thigh_XXXXXXXX_XXXXXX.mat";   % <-- edit
shankFile = "S01_walk01_shank_XXXXXXXX_XXXXXX.mat";   % <-- edit
fs         = 50;     % common analysis rate (Hz)
alpha      = 0.98;   % complementary filter weight (gyro vs accel)
flexSign   = +1;     % flip to -1 if bending the knee shows NEGATIVE angle
walkStart  = 6;      % seconds after the stomp sync where walking begins
g          = 9.81;

%% ---------- LOAD ----------
T = load(thighFile); T = T.data;
S = load(shankFile); S = S.data;

%% ---------- AUTOMATIC SYNC ----------
% The phones start logging at different moments (and their computers' clocks
% may differ), so each log has its own clock. We align them two ways and
% cross-check:
%   (1) cross-correlation of the high-passed |accel| of both phones. Both are
%       strapped to the same leg, so stomps and gait impacts show up in both.
%   (2) the first stomp spike found in each log.
maxLag_s = 20;     % largest start-time difference to search (seconds)
minCorr  = 0.30;   % below this, the cross-correlation is treated as unreliable

tzT = T.accel.t(1);   tzS = S.accel.t(1);       % each phone's own time zero

% |accel| of each phone on a uniform grid (own clock, starting at 0)
gridT = (0:1/fs:(T.accel.t(end) - tzT))';
gridS = (0:1/fs:(S.accel.t(end) - tzS))';
magT  = resampleTo(T.accel.t - tzT, vecnorm(T.accel.xyz, 2, 2), gridT);
magS  = resampleTo(S.accel.t - tzS, vecnorm(S.accel.xyz, 2, 2), gridS);
hpT   = magT - movmean(magT, fs);               % remove gravity / slow drift
hpS   = magS - movmean(magS, fs);

% (1) cross-correlation lag: shank clock is "lagXC" seconds ahead of thigh's
[c, lags] = xcorr(hpS, hpT, round(maxLag_s * fs), "coeff");
[cMax, iMax] = max(c);
lagXC = lags(iMax) / fs;

% (2) stomp-based lag
stT = findStomp(T.accel.t - tzT, T.accel.xyz);  % stomp time on thigh clock
stS = findStomp(S.accel.t - tzS, S.accel.xyz);  % stomp time on shank clock
lagStomp = stS - stT;

if cMax >= minCorr
    lag = lagXC;     method = "cross-correlation";
else
    lag = lagStomp;  method = "stomp detection";
end
fprintf("Sync: xcorr lag %.3f s (corr %.2f), stomp lag %.3f s -> using %s\n", ...
    lagXC, cMax, lagStomp, method);
if abs(lagXC - lagStomp) > 0.2
    warning("Sync methods disagree by %.2f s. Check the sync plot and the stomps.", ...
        abs(lagXC - lagStomp));
end
if cMax < minCorr
    warning("Weak cross-correlation (%.2f). Relying on stomp detection only.", cMax);
end

% Put both phones on the thigh clock, with the stomp at t = 0
tAT = T.accel.t - tzT - stT;        tGT = T.gyro.t - tzT - stT;
tAS = S.accel.t - tzS - lag - stT;  tGS = S.gyro.t - tzS - lag - stT;

% Common time grid
tStart = max([tAT(1), tGT(1), tAS(1), tGS(1)]);
tEnd   = min([tAT(end), tGT(end), tAS(end), tGS(end)]);
tt = (tStart:1/fs:tEnd)';

aT = resampleTo(tAT, T.accel.xyz, tt);
wT = resampleTo(tGT, T.gyro.xyz,  tt);
aS = resampleTo(tAS, S.accel.xyz, tt);
wS = resampleTo(tGS, S.gyro.xyz,  tt);

% Visual check: after syncing, the stomp spikes should line up on both phones
figure("Name", "Sync check");
plot(tt, vecnorm(aT, 2, 2)); hold on;
plot(tt, vecnorm(aS, 2, 2)); grid on;
xlim([tt(1), min(tt(end), 15)]);
xlabel("time since stomp (s)"); ylabel("|accel| (m/s^2)");
legend("thigh", "shank"); title("Sync check: stomps should overlap");

%% ---------- SEGMENT ANGLES AND KNEE FLEXION ----------
thThigh = segmentAngle(aT, wT, alpha, fs);   % thigh angle from vertical (deg)
thShank = segmentAngle(aS, wS, alpha, fs);   % shank angle from vertical (deg)

knee = flexSign * (thThigh - thShank);

% Zero the angle using the standing-still period before the stomp
still = tt < -0.5;
if nnz(still) < fs      % fallback if there is little pre-stomp data
    still = tt < tt(1) + 1;
end
knee = knee - median(knee(still));
knee = movmean(knee, 5);                     % light smoothing

kneeVel = movmean(gradient(knee, 1/fs), 5);  % deg/s

%% ---------- STRIDE DETECTION ----------
walk = tt >= walkStart;
[pk, loc] = findpeaks(knee(walk), tt(walk), ...
    "MinPeakProminence", 20, "MinPeakDistance", 0.6);   % swing-phase peaks

nS = numel(loc) - 1;
if nS < 3
    error("Fewer than 3 strides detected. Check the plot, mounting, and flexSign.");
end

ROM = nan(nS,1); impact = nan(nS,1); peakVel = nan(nS,1);
for i = 1:nS
    idx = tt >= loc(i) & tt < loc(i+1);
    ROM(i)     = max(knee(idx)) - min(knee(idx));
    impact(i)  = max(abs(vecnorm(aS(idx,:), 2, 2) - g));   % shank shock (m/s^2)
    peakVel(i) = max(abs(kneeVel(idx)));
end
strideTime = diff(loc(:));

%% ---------- FEATURES ----------
F = table();
F.nStrides          = nS;
F.cadence_spm       = 60 / mean(strideTime) * 2;           % steps per minute
F.peakFlexion_mean  = mean(pk(1:nS));
F.peakFlexion_std   = std(pk(1:nS));
F.ROM_mean          = mean(ROM);
F.ROM_std           = std(ROM);
F.strideTime_mean_s = mean(strideTime);
F.strideTime_CV_pct = 100 * std(strideTime) / mean(strideTime);
F.impact_mean       = mean(impact);
F.impact_max        = max(impact);
F.peakKneeVel_mean  = mean(peakVel);
disp(F);

%% ---------- COMPARE TO "SAFE ZONES" ----------
% !! APPROXIMATE TEXTBOOK RANGES for healthy adults walking at a comfortable
% speed. Not a clinical standard. Ranges shift with walking speed, age and
% body size, so ideally replace them with mean +/- 2 SD from an open dataset
% matched to your walkers and treadmill speed.
%   peakFlexion_mean  : peak knee flexion in swing, about 60 deg in textbooks
%   ROM_mean          : swing peak (~60) minus near-full extension (~0-5)
%   strideTime_mean_s : one stride = two steps; typical 80-110 steps/min
%   strideTime_CV_pct : stride-to-stride variability (rough estimate)
%   cadence_spm       : steps per minute
% Impact (shank acceleration) is NOT checked: phone-on-skin readings depend
% too much on strap tightness for a fixed threshold. Compare it per person.
zones = struct( ...
    "peakFlexion_mean",  [50 70], ...
    "ROM_mean",          [50 70], ...
    "strideTime_mean_s", [1.0 1.5], ...
    "strideTime_CV_pct", [0 4], ...
    "cadence_spm",       [80 120]);

names = fieldnames(zones);
fprintf("\nSafe-zone check (placeholder ranges):\n");
for i = 1:numel(names)
    v  = F.(names{i});
    lo = zones.(names{i})(1);  hi = zones.(names{i})(2);
    status = "within";
    if v < lo || v > hi, status = "OUTSIDE"; end
    fprintf("  %-18s %8.2f  [%g - %g]  -> %s\n", names{i}, v, lo, hi, status);
end

%% ---------- EXPORT FOR THE APP TEAMMATE ----------
writetable(F, "knee_features.csv");
writetable(table(tt, knee, kneeVel, thThigh, thShank), "knee_signals.csv");
fprintf("\nWrote knee_features.csv and knee_signals.csv\n");

%% ---------- PLOT ----------
figure("Name", "Knee flexion");
plot(tt, knee); hold on; grid on;
plot(loc, pk, "rv", "MarkerFaceColor", "r");
xline(walkStart, "--k", "walking starts");
xlabel("time since stomp (s)"); ylabel("knee flexion (deg)");
title("Knee flexion angle with detected stride peaks");

%% ---------- LOCAL FUNCTIONS ----------
function tStomp = findStomp(t, a)
    % First large acceleration spike in the first 20 s = the stomp.
    mag = vecnorm(a, 2, 2);
    win = t <= t(1) + 20;
    thr = 0.6 * max(mag(win));
    idx = find(win & mag > thr, 1, "first");
    tStomp = t(idx);
end

function Y = resampleTo(t, X, tq)
    [t, ia] = unique(t);       % guard against duplicate timestamps
    X = X(ia, :);
    Y = interp1(t, X, tq, "linear");
    Y = fillmissing(Y, "nearest");
end

function th = segmentAngle(a, w, alpha, fs)
    % Phone long axis (y) along the limb, screen facing outward, so rotation
    % about z is the sagittal-plane (knee bending) motion.
    thAcc = atan2d(a(:,1), a(:,2));     % tilt from gravity (noisy when moving)
    wz    = rad2deg(w(:,3));            % rotation rate about z (deg/s)
    dt    = 1 / fs;
    th    = zeros(size(thAcc));
    th(1) = thAcc(1);
    for k = 2:numel(th)
        th(k) = alpha * (th(k-1) + wz(k) * dt) + (1 - alpha) * thAcc(k);
    end
end
