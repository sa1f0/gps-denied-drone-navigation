--[[
Stick takeover on the Pixhawk itself, for ArduCopter 4.7 with SCR_ENABLE 1.

Moving any stick while a computer flies the drone switches to Alt Hold, so the pilot has it. The Pi does the
same, but this still works when the Pi has crashed or its cable came off.

It acts in every mode where a computer flies (see AUTOMATIC below), while armed and flying. In the other modes
the sticks already fly the drone, and this script does nothing.

The rules match PilotTakeover and StickGuard in localnav/x500_guided.py:
  - Roll, pitch and yaw count from their centre.
  - Throttle counts once it has rested near the middle, because arming needs it all the way down.
  - While landing, only pushing the throttle up counts. Pilots lower it as the drone comes down.
  - The pilot may switch to such a mode while still holding a stick over. So outside GUIDED, a stick counts
    only after it has been back in its middle.
  - A move must show twice in a row, in the same direction, so one bad radio message changes nothing.
]]

-- A setting that exists only while this script runs, so the app's check can tell that it does.
if param:add_table(72, "STKT_", 1) then param:add_param(72, 1, "VERSION", 2) end

local ALT_HOLD, GUIDED, LAND = 2, 4, 9
-- Auto, Guided, RTL, Circle, Land, Brake, Avoid ADSB, Guided without GPS, Smart RTL, Follow, Auto RTL
local AUTOMATIC = { [3] = true, [4] = true, [6] = true, [7] = true, [9] = true, [17] = true, [19] = true,
                    [20] = true, [21] = true, [23] = true, [27] = true }
local MOVED = 0.15             -- of the stick's travel
local CENTRED = 0.1
local THROTTLE_CENTRED = 0.2
local THROTTLE_STILL_MS = 700
local EVERY_MS = 40
local WARNING = 4

local AXES = { "ROLL", "PITCH", "YAW", "THROTTLE" }
local sticks = {}
local last_mode = -1
local centred = {}             -- sticks that have been in their middle since a computer began to fly
local before = {}              -- the moves seen last time
local rest, still_at, still_since = nil, nil, nil
local restore_at = nil

local function read_calibration()
    for _, axis in ipairs(AXES) do
        local channel = param:get("RCMAP_" .. axis)
        if not channel then return false end
        local name = string.format("RC%d_", math.floor(channel))
        local low, mid, high = param:get(name .. "MIN"), param:get(name .. "TRIM"), param:get(name .. "MAX")
        local reversed = param:get(name .. "REVERSED")
        if not (low and mid and high and reversed) then return false end
        if axis == "THROTTLE" then mid = (low + high) / 2 end      -- its TRIM is usually the lowest position
        if mid - low < 150 or high - mid < 150 then return false end
        sticks[axis] = { channel = math.floor(channel), low = low, mid = mid, high = high, sign = reversed > 0 and -1 or 1 }
    end
    return true
end

local function position(axis)
    local s = sticks[axis]
    local raw = rc:get_pwm(s.channel)
    if not raw or raw < 750 or raw > 2250 then return nil end
    local value = raw >= s.mid and (raw - s.mid) / (s.high - s.mid) or (raw - s.mid) / (s.mid - s.low)
    return value * s.sign
end

local function forget()
    before, centred, rest, still_at, still_since = {}, {}, nil, nil, nil
end

-- Which sticks the pilot has moved, or nil without good radio.
local function moves(now, mode)
    local found = {}
    for _, axis in ipairs(AXES) do
        local value = position(axis)
        if not value then return nil end
        if axis ~= "THROTTLE" then
            if math.abs(value) <= CENTRED then centred[axis] = true end
            if math.abs(value) >= MOVED and (centred[axis] or mode == GUIDED) then found[axis] = value end
        elseif not rest then
            if math.abs(value) > THROTTLE_CENTRED or not still_at or math.abs(value - still_at) > 0.03 then
                still_at, still_since = value, now
            elseif now - still_since >= THROTTLE_STILL_MS then
                rest = value
            end
        else
            local change = value - rest
            local size = mode == LAND and change or math.abs(change)
            if size >= MOVED and math.abs(value) > math.abs(rest) then found[axis] = change end
        end
    end
    return found
end

local function watch()
    local now, mode = millis():tofloat(), vehicle:get_mode()

    -- After a takeover in a vision hold, the position must come from GPS again. Alt Hold doesn't use it,
    -- but the next Loiter or RTL does.
    if restore_at and now >= restore_at then
        restore_at = nil
        if ahrs:get_posvelyaw_source_set() ~= 0 then
            ahrs:set_posvelyaw_source_set(0)
            gcs:send_text(WARNING, "Position source is back on GPS")
        end
    end

    if mode ~= last_mode then
        if not AUTOMATIC[last_mode] then forget() end
        last_mode = mode
    end
    if not (arming:is_armed() and vehicle:get_likely_flying() and AUTOMATIC[mode]) or not rc:has_valid_input() then
        before = {}
        return
    end
    local found = moves(now, mode)
    if found then
        for axis, value in pairs(found) do
            if before[axis] and before[axis] * value > 0 then
                if vehicle:set_mode(ALT_HOLD) then
                    gcs:send_text(WARNING, "Pilot moved " .. string.lower(axis) .. ": Alt Hold")
                    restore_at = now + 300
                end
                found = {}
                break
            end
        end
    end
    before = found or {}
end

function update()
    local ok, problem = pcall(watch)
    if not ok then
        gcs:send_text(3, "Stick takeover: " .. tostring(problem))
        return update, 1000
    end
    return update, EVERY_MS
end

function start()
    if arming:is_armed() then return start, 1000 end               -- read the calibration on the ground only
    if not read_calibration() then
        gcs:send_text(3, "Stick takeover is OFF: calibrate the transmitter")
        return start, 10000
    end
    gcs:send_text(6, "Stick takeover is on")
    return update, 1000
end

return start()
