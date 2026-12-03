%% LOG_KNEE_SENSOR.m
% Run this on EACH phone (MATLAB Mobile). One phone is taped ABOVE the knee
% (role = "thigh"), the other BELOW the knee (role = "shank").
%
% Logs: accelerometer, gyroscope, magnetometer, orientation (and optional GPS)
% and saves everything to a .mat file for ANALYZE_KNEE_PAIR.m.
%
% MOUNTING (same on both phones):
%   - Tape the phone to the SIDE of the leg, screen facing outward.
%   - Top of the phone points UP toward the hip, long edge along the leg.
%   - The phone's z-axis (out of the screen) is then the knee's bending axis.
%
% PROTOCOL for each trial (start both phones within a few seconds of each other):
%   1. Start the script on both phones.
%   2. Stand still and relaxed, legs straight, for ~3 s.
%   3. STOMP hard 3 times (both phones feel it; used to sync the two logs).
%   4. Walk normally until the recording ends.

clear; clc; close all;

%% ---------- SETTINGS (edit per phone) ----------
role        = "thigh";   % "thigh" (above knee) or "shank" (below knee)
subjectID   = "S01";
trialName   = "walk01";
fs_target   = 50;        % Hz (device may not reach this exactly)
duration_s  = 60;        % recording length in seconds
countdown_s = 10;        % time to get into position before logging starts
useGPS      = false;     % GPS is useless indoors / for gait; leave off

%% ---------- CONNECT AND CONFIGURE SENSORS ----------
m = mobiledev;           % connects to the phone's sensors

try
    m.SampleRate = fs_target;
catch
    warning("Could not set SampleRate to %d Hz. Using the device default.", fs_target);
end

m.AccelerationSensorEnabled    = 1;   % m/s^2 (includes gravity)
m.AngularVelocitySensorEnabled = 1;   % rad/s
m.MagneticSensorEnabled        = 1;   % microtesla
m.OrientationSensorEnabled     = 1;   % degrees [azimuth pitch roll]
m.PositionSensorEnabled        = double(useGPS);

discardlogs(m);          % clear any old data

%% ---------- COUNTDOWN ----------
for k = countdown_s:-1:1
    fprintf("Starting in %2d s ... (%s phone)\n", k, role);
    pause(1);
end

%% ---------- RECORD ----------
startTime = datetime("now");
m.Logging = 1;
fprintf("\n*** LOGGING (%s) ***\n", role);
fprintf("Stand still 3 s -> STOMP 3 times -> walk normally.\n");
pause(duration_s);
m.Logging = 0;
fprintf("Done. Retrieving data...\n");

%% ---------- RETRIEVE LOGS ----------
[a,  ta] = accellog(m);     % N x 3 [x y z]
[w,  tw] = angvellog(m);    % N x 3 [x y z]
[mg, tm] = magfieldlog(m);  % N x 3 [x y z]
[o,  to] = orientlog(m);    % N x 3 [azimuth pitch roll]

data = struct();
data.meta = struct( ...
    "role", role, "subjectID", subjectID, "trialName", trialName, ...
    "fs_target", fs_target, "duration_s", duration_s, ...
    "startTime", startTime, ...
    "units", "accel m/s^2, gyro rad/s, mag uT, orient deg");
data.accel  = struct("t", ta, "xyz", a);
data.gyro   = struct("t", tw, "xyz", w);
data.mag    = struct("t", tm, "xyz", mg);
data.orient = struct("t", to, "aziPitchRoll", o);

try
    data.meta.initialTimestamp = m.InitialTimestamp;   % wall-clock start of first sample
catch
    data.meta.initialTimestamp = "";
end

if useGPS
    [p, tp] = poslog(m);    % [lat lon speed course altitude hAccuracy]
    data.gps = struct("t", tp, "values", p);
end

%% ---------- SANITY CHECK ----------
effFs = 1 / median(diff(ta));
fprintf("Accel samples: %d | effective rate: %.1f Hz (target %d)\n", ...
    numel(ta), effFs, fs_target);
fprintf("Gyro  samples: %d | Mag: %d | Orient: %d\n", ...
    numel(tw), numel(tm), numel(to));
if effFs < 0.8 * fs_target
    warning("Effective sample rate is well below target. Close other apps and retry.");
end

figure("Name", "Quick check - " + role);
subplot(2,1,1); plot(ta, vecnorm(a,2,2)); grid on;
ylabel("|accel| (m/s^2)"); title("Look for 3 sharp spikes (stomps) near the start");
subplot(2,1,2); plot(tw, w); grid on;
ylabel("gyro (rad/s)"); xlabel("time (s)"); legend("x","y","z");

%% ---------- SAVE ----------
stamp = string(datetime("now", "Format", "yyyyMMdd_HHmmss"));
fname = sprintf("%s_%s_%s_%s.mat", subjectID, trialName, role, stamp);
save(fullfile(pwd, fname), "data");
fprintf("Saved: %s\n", fname);
