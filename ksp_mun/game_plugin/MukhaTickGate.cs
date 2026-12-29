using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using UnityEngine;

namespace Mukha.Ksp
{
    [KSPAddon(KSPAddon.Startup.Flight, false)]
    [DefaultExecutionOrder(32000)]
    public sealed class MukhaTickGate : MonoBehaviour
    {
        private const string Schema = "MUKHA_KSP_V1";
        private const string StageLock = "MukhaTickGateStage";
        private const int MaxSteps = 64;
        private const float AppliedTolerance = 1e-6f;
        private const float StepTimeoutSeconds = 30f;
        private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;
        private readonly string epoch = Guid.NewGuid().ToString("N");

        private string mailbox;
        private bool enabledByMarker;
        private bool resumeSaved;
        private float savedScale;
        private float savedMaximumDelta;
        private float stepDelta;
        private Vessel vessel;
        private MethodInfo krpcAutopilot;
        private string episode = "";
        private long tick;
        private int idleCallbacks;
        private int extraCallbacks;
        private int mixerCalls;
        private int observed;
        private int controlsObserved;
        private float lastFixedTime;
        private float deadline;
        private int quietFrames;
        private double idleUniversalTime;
        private double requestUniversalTime;
        private bool ready;
        private bool completed;
        private string fault;
        private string unsentResponse;
        private Request active;
        private Axes lastApplied;
        private float peakError;
        private double preStepVerticalSpeed;
        private double preStepHorizontalSpeed;
        private string preStepSituation;

        private void Awake()
        {
            mailbox = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "MukhaGate"));
            string marker = Path.Combine(mailbox, "enable.txt");
            enabledByMarker = File.Exists(marker) && File.ReadAllText(marker).Trim() == Schema;
        }

        private void LateUpdate()
        {
            if (!enabledByMarker)
                return;

            try
            {
                UpdateGate();
            }
            catch (Exception error)
            {
                Fail("exception_" + error.GetType().Name);
                Debug.LogError("[MukhaTickGate] " + error);
            }
        }

        private void UpdateGate()
        {
            if (!resumeSaved)
            {
                Vessel candidate = FlightGlobals.ActiveVessel;
                if (!FlightDriver.flightStarted || candidate == null || !candidate.loaded || candidate.packed)
                    return;
                vessel = candidate;
                savedScale = Time.timeScale;
                savedMaximumDelta = Time.maximumDeltaTime;
                stepDelta = Time.fixedDeltaTime;
                resumeSaved = true;
                InputLockManager.SetControlLock(ControlTypes.STAGING, StageLock);
                vessel.OnPostAutopilotUpdate += SupplyControls;
                Pause();
                krpcAutopilot = FindKrpcAutopilotProbe();
                if (!Finite(stepDelta) || stepDelta <= 0f)
                    Fail("invalid_fixed_delta");
            }

            if (fault != null)
            {
                Pause();
                PublishPending();
                return;
            }
            if (active != null && !completed)
            {
                if (Time.realtimeSinceStartup > deadline)
                    Fail("step_timeout");
                return;
            }

            Pause();
            if (unsentResponse != null)
            {
                PublishPending();
                return;
            }
            if (!ready || completed)
            {
                // Wait for a paused frame after issuing timeScale=0. FixedUpdate
                // will independently flag any unexpected additional tick.
                if (++quietFrames < 2)
                    return;
                idleUniversalTime = Planetarium.GetUniversalTime();
                if (completed)
                {
                    Request request = active;
                    string response = MakeResponse("OK", "", request);
                    active = null;
                    completed = false;
                    QueueResponse(response);
                }
                else
                {
                    QueueResponse(MakeResponse("READY", "", null));
                    ready = true;
                }
                return;
            }

            double now = Planetarium.GetUniversalTime();
            if (!Finite(now) || Math.Abs(now - idleUniversalTime) > 1e-6)
            {
                Fail("universal_time_moved_while_waiting");
                return;
            }
            ReadRequest();
        }

        private void ReadRequest()
        {
            string path = Path.Combine(mailbox, "request.txt");
            string line;
            try
            {
                // Taking ownership by rename cannot delete a replacement request.
                // The unique name also prevents a stale game scene from consuming it twice.
                string owned = Path.Combine(mailbox, "request." + epoch + ".processing");
                File.Move(path, owned);
                try
                {
                    line = new FileInfo(owned).Length <= 512 ? File.ReadAllText(owned) : "";
                }
                finally
                {
                    File.Delete(owned);
                }
            }
            catch (IOException)
            {
                return;
            }

            Request request = Request.Parse(line);
            string reason = Rejection(request);
            if (reason != null)
            {
                QueueResponse(MakeResponse("REJECTED", reason, request));
                return;
            }

            episode = request.Episode;
            active = request;
            observed = 0;
            controlsObserved = 0;
            mixerCalls = 0;
            peakError = 0f;
            quietFrames = 0;
            completed = false;
            requestUniversalTime = Planetarium.GetUniversalTime();
            SampleBeforeStep();
            deadline = Time.realtimeSinceStartup + StepTimeoutSeconds;
            // Allow no more than one fixed interval of game time per rendered frame.
            // The fixed callback counts actual ticks and detects any overshoot.
            Time.maximumDeltaTime = stepDelta;
            Time.timeScale = 1f;
        }

        private string Rejection(Request request)
        {
            if (request == null)
                return "malformed_request";
            if (!String.Equals(request.Epoch, epoch, StringComparison.Ordinal))
                return "stale_epoch";
            if (episode.Length != 0 && !String.Equals(episode, request.Episode, StringComparison.Ordinal))
                return "wrong_episode";
            if (request.Tick != tick || tick > Int64.MaxValue - request.Steps)
                return "wrong_tick";
            return FlightStateProblem();
        }

        private string FlightStateProblem()
        {
            if (vessel == null || FlightGlobals.ActiveVessel != vessel || !vessel.loaded || vessel.packed)
                return "vessel_unavailable";
            if (FlightDriver.Pause || TimeWarp.CurrentRateIndex != 0 || Math.Abs(Time.fixedDeltaTime - stepDelta) > 1e-7f)
                return "nonstandard_clock";
            if (vessel.ActionGroups[KSPActionGroup.SAS] || StockAutopilot() || KrpcAutopilot())
                return "autopilot_engaged";
            return null;
        }

        private bool StockAutopilot()
        {
            return vessel != null && vessel.Autopilot != null && vessel.Autopilot.Enabled;
        }

        private bool KrpcAutopilot()
        {
            return vessel != null && krpcAutopilot != null && (bool)krpcAutopilot.Invoke(null, new object[] { vessel });
        }

        private static MethodInfo FindKrpcAutopilotProbe()
        {
            Assembly assembly = AppDomain.CurrentDomain.GetAssemblies().FirstOrDefault(
                item => item.GetName().Name == "KRPC.SpaceCenter");
            if (assembly == null)
                return null;

            Type autopilot = assembly.GetType("KRPC.SpaceCenter.Services.AutoPilot", true);
            MethodInfo method = autopilot.GetMethod("IsAutoPilotEngaged", BindingFlags.Static | BindingFlags.NonPublic,
                null, new[] { typeof(Vessel) }, null);
            if (method == null || method.ReturnType != typeof(bool))
                throw new NotSupportedException("Cannot verify kRPC auto-pilot state with this assembly.");
            return method;
        }

        private void SupplyControls(FlightCtrlState state)
        {
            if (active == null || completed || fault != null)
            {
                Axes.Zero.Apply(state);
                return;
            }

            try
            {
                string issue = FlightStateProblem();
                if (!Time.inFixedTimeStep || issue != null)
                {
                    Axes.Zero.Apply(state);
                    if (issue != null)
                        Fail(issue);
                    return;
                }
                active.Axes.Apply(state);
                ++mixerCalls;
            }
            catch (Exception error)
            {
                Axes.Zero.Apply(state);
                Fail("mixer_exception_" + error.GetType().Name);
            }
        }

        private void FixedUpdate()
        {
            if (!resumeSaved)
                return;

            lastFixedTime = Time.fixedTime;
            if (active == null || completed || fault != null)
            {
                if (completed)
                    ++extraCallbacks;
                else
                    ++idleCallbacks;
                Fail("unexpected_fixed_tick");
                return;
            }

            try
            {
                ++tick;
                ++observed;
                string issue = FlightStateProblem();
                if (issue != null || mixerCalls != 1)
                {
                    Fail(issue ?? "missing_or_repeated_post_autopilot_sample");
                    return;
                }
                mixerCalls = 0;
                FlightCtrlState actual = vessel.ctrlState;
                lastApplied = Axes.From(actual);
                float error = active.Axes.Error(lastApplied);
                if (!Finite(error) || error > AppliedTolerance || HasOtherAxes(actual))
                {
                    Fail("applied_control_mismatch");
                    return;
                }
                ++controlsObserved;
                peakError = Math.Max(peakError, error);
                if (observed == active.Steps)
                {
                    completed = true;
                    // Physics still needs the already sampled control for this tick.
                    // Pause and neutralize the inputs in LateUpdate, after physics.
                    Time.timeScale = 0f;
                }
                else
                {
                    SampleBeforeStep();
                }
            }
            catch (Exception error)
            {
                Fail("fixed_exception_" + error.GetType().Name);
            }
        }

        private void SampleBeforeStep()
        {
            preStepVerticalSpeed = vessel.verticalSpeed;
            preStepHorizontalSpeed = vessel.horizontalSrfSpeed;
            preStepSituation = vessel.situation.ToString();
        }

        private static bool HasOtherAxes(FlightCtrlState state)
        {
            return state.X != 0f || state.Y != 0f || state.Z != 0f || state.wheelSteer != 0f ||
                state.wheelThrottle != 0f || state.rollTrim != 0f || state.pitchTrim != 0f ||
                state.yawTrim != 0f || state.wheelSteerTrim != 0f || state.wheelThrottleTrim != 0f || state.killRot ||
                (state.custom_axes != null && state.custom_axes.Any(value => value != 0f));
        }

        private void Pause()
        {
            Time.timeScale = 0f;
            if (vessel != null && vessel.ctrlState != null)
                Axes.Zero.Apply(vessel.ctrlState);
            if (FlightInputHandler.state != null)
                Axes.Zero.Apply(FlightInputHandler.state);
        }

        private void Fail(string issue)
        {
            if (fault == null)
            {
                fault = issue;
                Pause();
                try
                {
                    QueueResponse(MakeResponse("FAULT", fault, active));
                }
                catch (Exception error)
                {
                    // Preserve phase and ownership even when game-state sampling failed.
                    var response = new StringBuilder();
                    AddEnvelope(response, "FAULT", fault, active);
                    Add(response, "telemetry_error", error.GetType().Name);
                    QueueResponse(response.ToString());
                }
            }
        }

        private void AddEnvelope(StringBuilder result, string status, string reason, Request request)
        {
            Add(result, "schema", Schema);
            Add(result, "status", status);
            Add(result, "reason", reason);
            Add(result, "epoch", epoch);
            Add(result, "episode", request == null ? episode : request.Episode);
            Add(result, "request_tick", request == null ? -1L : request.Tick);
            Add(result, "requested_steps", request == null ? 0 : request.Steps);
            Add(result, "tick", tick);
            Add(result, "observed_steps", request != null && request == active ? observed : 0);
            Add(result, "controls_observed_steps", request != null && request == active ? controlsObserved : 0);
            Add(result, "idle_fixed_callbacks", idleCallbacks);
            Add(result, "extra_fixed_callbacks", extraCallbacks);
            Add(result, "neutral_waiting", Time.timeScale == 0f &&
                (vessel == null || (Axes.From(vessel.ctrlState).Error(Axes.Zero) == 0f && !HasOtherAxes(vessel.ctrlState))));
        }

        private string MakeResponse(string status, string reason, Request request)
        {
            var result = new StringBuilder(1024);
            AddEnvelope(result, status, reason, request);
            Axes applied = status == "READY" || status == "REJECTED" ? Axes.Zero : lastApplied;
            Add(result, "throttle", applied.Throttle);
            Add(result, "pitch", applied.Pitch);
            Add(result, "yaw", applied.Yaw);
            Add(result, "roll", applied.Roll);
            Add(result, "peak_applied_error", peakError);
            Add(result, "sas", vessel != null && vessel.ActionGroups[KSPActionGroup.SAS]);
            Add(result, "stock_autopilot", StockAutopilot());
            Add(result, "krpc_autopilot", KrpcAutopilot());
            Add(result, "autopilot", StockAutopilot() || KrpcAutopilot());
            Add(result, "warp_rate_index", TimeWarp.CurrentRateIndex);
            Add(result, "time_scale", Time.timeScale);
            Add(result, "fixed_time_seconds", lastFixedTime);
            Add(result, "ut_seconds", Planetarium.GetUniversalTime());
            Add(result, "start_ut_seconds", requestUniversalTime);
            Add(result, "dt_seconds", stepDelta);
            if (vessel != null)
            {
                Add(result, "vessel_id", vessel.id.ToString("D"));
                Add(result, "vessel_name", vessel.vesselName);
                Add(result, "body", vessel.mainBody.bodyName);
                Add(result, "situation", vessel.situation.ToString());
                Add(result, "landed_or_splashed", vessel.LandedOrSplashed);
                Add(result, "part_count", vessel.parts.Count);
                Add(result, "latitude_deg", vessel.latitude);
                Add(result, "longitude_deg", vessel.longitude);
                Add(result, "altitude_m", vessel.altitude);
                Add(result, "radar_altitude_m", vessel.radarAltitude);
                Add(result, "vertical_speed_mps", vessel.verticalSpeed);
                Add(result, "horizontal_speed_mps", vessel.horizontalSrfSpeed);
                Add(result, "pre_step_situation", preStepSituation);
                Add(result, "pre_step_vertical_speed_mps", preStepVerticalSpeed);
                Add(result, "pre_step_horizontal_speed_mps", preStepHorizontalSpeed);
                Add(result, "surface_velocity_world_mps", Vector(vessel.srf_velocity));
                Add(result, "angular_velocity", Vector(vessel.angularVelocity));
                Add(result, "up_world", Vector(vessel.upAxis));
                Quaternion rotation = vessel.ReferenceTransform.rotation;
                Add(result, "vessel_reference_rotation_xyzw", String.Join(",", Number(rotation.x), Number(rotation.y), Number(rotation.z), Number(rotation.w)));
            }
            return result.ToString();
        }

        private void QueueResponse(string response)
        {
            unsentResponse = response;
            PublishPending();
        }

        private void PublishPending()
        {
            if (unsentResponse == null)
                return;
            string target = Path.Combine(mailbox, "response.txt");
            string temporary = Path.Combine(mailbox, "response." + epoch + ".tmp");
            try
            {
                File.WriteAllText(temporary, unsentResponse, new UTF8Encoding(false));
                if (File.Exists(target))
                    File.Replace(temporary, target, null);
                else
                    File.Move(temporary, target);
                unsentResponse = null;
            }
            catch (IOException)
            {
                // A Windows reader may temporarily hold the old file without Delete sharing.
                // No next request is admitted while a response remains unpublished.
            }
        }

        private void OnDestroy()
        {
            if (!resumeSaved)
                return;
            Pause();
            if (vessel != null)
                vessel.OnPostAutopilotUpdate -= SupplyControls;
            InputLockManager.RemoveControlLock(StageLock);
            Time.maximumDeltaTime = savedMaximumDelta;
            // Do not release a paused, still-live flight on unexpected component loss.
            if (!HighLogic.LoadedSceneIsFlight)
                Time.timeScale = savedScale;
        }

        private static string Vector(Vector3d value)
        {
            return String.Join(",", Number(value.x), Number(value.y), Number(value.z));
        }

        private static string Number(double value) { return value.ToString("R", Invariant); }
        private static bool Finite(double value) { return !Double.IsNaN(value) && !Double.IsInfinity(value); }
        private static void Add(StringBuilder target, string key, string value)
        {
            target.Append(key).Append('=').Append((value ?? "").Replace('\r', ' ').Replace('\n', ' ')).Append('\n');
        }
        private static void Add(StringBuilder target, string key, bool value) { Add(target, key, value ? "true" : "false"); }
        private static void Add(StringBuilder target, string key, long value) { Add(target, key, value.ToString(Invariant)); }
        private static void Add(StringBuilder target, string key, double value) { Add(target, key, Number(value)); }

        private sealed class Request
        {
            internal string Epoch;
            internal string Episode;
            internal long Tick;
            internal int Steps;
            internal Axes Axes;

            internal static Request Parse(string line)
            {
                string[] parts = line.TrimEnd('\r', '\n').Split('\t');
                var result = new Request();
                if (parts.Length != 9 || parts[0] != Schema || !GoodEpisode(parts[2]) ||
                    !Int64.TryParse(parts[3], NumberStyles.None, Invariant, out result.Tick) ||
                    !Int32.TryParse(parts[4], NumberStyles.None, Invariant, out result.Steps) ||
                    result.Steps < 1 || result.Steps > MaxSteps ||
                    !Axes.Parse(parts, out result.Axes))
                    return null;
                result.Epoch = parts[1];
                result.Episode = parts[2];
                return result;
            }

            private static bool GoodEpisode(string text)
            {
                return text.Length >= 1 && text.Length <= 64 && text.All(character =>
                    (character >= 'A' && character <= 'Z') || (character >= 'a' && character <= 'z') ||
                    (character >= '0' && character <= '9') || character == '.' || character == '_' || character == '-');
            }
        }

        private struct Axes
        {
            internal static readonly Axes Zero = new Axes();
            internal float Throttle;
            internal float Pitch;
            internal float Yaw;
            internal float Roll;

            internal static Axes From(FlightCtrlState state)
            {
                return new Axes { Throttle = state.mainThrottle, Pitch = state.pitch, Yaw = state.yaw, Roll = state.roll };
            }

            internal static bool Parse(string[] parts, out Axes axes)
            {
                axes = Zero;
                return TryAxis(parts[5], 0f, out axes.Throttle) && TryAxis(parts[6], -1f, out axes.Pitch) &&
                    TryAxis(parts[7], -1f, out axes.Yaw) && TryAxis(parts[8], -1f, out axes.Roll);
            }

            private static bool TryAxis(string text, float minimum, out float axis)
            {
                return Single.TryParse(text, NumberStyles.Float, Invariant, out axis) && Finite(axis) && axis >= minimum && axis <= 1f;
            }

            internal float Error(Axes actual)
            {
                return Math.Max(Math.Max(Math.Abs(Throttle - actual.Throttle), Math.Abs(Pitch - actual.Pitch)),
                    Math.Max(Math.Abs(Yaw - actual.Yaw), Math.Abs(Roll - actual.Roll)));
            }

            internal void Apply(FlightCtrlState state)
            {
                state.NeutralizeAll();
                state.killRot = false;
                if (state.custom_axes != null)
                    Array.Clear(state.custom_axes, 0, state.custom_axes.Length);
                state.mainThrottle = Throttle;
                state.pitch = Pitch;
                state.yaw = Yaw;
                state.roll = Roll;
            }
        }
    }
}
