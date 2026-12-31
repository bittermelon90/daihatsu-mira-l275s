"""hands.py : writes extension/hands.lua, the script for Custom Shaders Patch that moves the left hand of the driver and the gear lever. All poses come from driver.py; the script only blends them and decides when the hand goes to the lever.
Without the patch the game plays the plain movements animations/shift.ksanim and car_shift.ksanim instead."""
import numpy as np
import interior as I

LUA = r'''-- Left hand of the driver and gear lever. Written by hands.py: do not change it here.
-- The hand leaves the wheel shortly before a gear change is due (it learns at which engine speeds the driver changes gear), moves the
-- lever through its H pattern together with the gear of the car and goes back to the wheel. It also learns places where the driver stays in gear.
local NAMES, PLACE, RIM, OFF, KNOB, NEAR, FINGERS = %(data)s
local PIVOT, SHIFT, STEP = %(lever)s
local ARM, ALL = 5, #NAMES
local GO, FAST, BACK = .32, .15, .32                    -- seconds from the wheel to the lever, the same when the change already runs, and back
local WAIT, STAY, PATIENCE = .34, .12, 2.4              -- how long before the change the hand should be there, how long it stays, when it gives up waiting

local acos, sin, sqrt, abs, min, max, floor, tan = math.acos, math.sin, math.sqrt, math.abs, math.min, math.max, math.floor, math.tan
local function clamp(x, a, b) return x < a and a or x > b and b or x end
local function smooth(x) x = clamp(x, 0, 1); return x * x * (3 - 2 * x) end
local function ease(x) return x * x * x * (10 - 15 * x + 6 * x * x) end

-- n turns between a (from place ia) and b (from place ib), written to o
local function slerp(a, ia, b, ib, w, o, n)
  for j = 1, 4 * n, 4 do
    local ax, ay, az, aw, bx, by, bz, bw = a[ia + j], a[ia + j + 1], a[ia + j + 2], a[ia + j + 3], b[ib + j], b[ib + j + 1], b[ib + j + 2], b[ib + j + 3]
    local d, u, v = ax * bx + ay * by + az * bz + aw * bw, 1 - w, w
    if d < 0 then d, bx, by, bz, bw = -d, -bx, -by, -bz, -bw end
    if d < .99999 then local t = acos(d); local s = sin(t); u, v = sin(u * t) / s, sin(v * t) / s end
    local x, y, z, q = u * ax + v * bx, u * ay + v * by, u * az + v * bz, u * aw + v * bw
    local l = 1 / sqrt(x * x + y * y + z * z + q * q)
    o[j], o[j + 1], o[j + 2], o[j + 3] = x * l, y * l, z * l, q * l
  end
  return o
end

local function new() local t = {}; for i = 1, 4 * ALL do t[i] = 0 end; return t end
local A, B, C, D, E, F, P0, P1, P2, P3, Q, H1, H2 = new(), new(), new(), new(), new(), new(), new(), new(), new(), new(), new(), new(), new()

local function grid(T, u, v, o)                          -- place of the lever: u front +1, back -1; v 1st and 2nd gear +1, 3rd and 4th 0, 5th and reverse -1
  local x, y = clamp(u + 1, 0, 1.999), clamp(v + 1, 0, 1.999); local a, b = floor(x), floor(y); local i = (a * 3 + b) * 4 * ARM
  return slerp(slerp(T, i, T, i + 4 * ARM, y - b, A, ARM), 0, slerp(T, i + 12 * ARM, T, i + 16 * ARM, y - b, B, ARM), 0, x - a, o, ARM)
end

-- turns of all joints: th = steering (degrees, to the right +), s = way (0 wheel, 1 lever), g = hold (0 pushing, 1 pulling)
local function pose(th, s, g, u, v)
  local i = clamp((th + 360) / STEP, 0, #RIM / (4 * ARM) - 1.001); local k = floor(i); local w = i - k; k = k * 4 * ARM
  slerp(RIM, k, RIM, k + 4 * ARM, w, P0, ARM); slerp(OFF, k, OFF, k + 4 * ARM, w, P1, ARM)
  if g <= 0 then grid(NEAR.push, u, v, P2); grid(KNOB.push, u, v, P3)
  elseif g >= 1 then grid(NEAR.pull, u, v, P2); grid(KNOB.pull, u, v, P3)
  else
    slerp(grid(NEAR.push, u, v, C), 0, grid(NEAR.pull, u, v, D), 0, g, P2, ARM); slerp(grid(KNOB.push, u, v, C), 0, grid(KNOB.pull, u, v, D), 0, g, P3, ARM)
  end
  slerp(P0, 0, P1, 0, s, C, ARM); slerp(P1, 0, P2, 0, s, D, ARM); slerp(P2, 0, P3, 0, s, E, ARM)
  slerp(C, 0, D, 0, s, A, ARM); slerp(D, 0, E, 0, s, B, ARM); slerp(A, 0, B, 0, s, Q, ARM)
  -- fingers open first and close at the end
  local n = ALL - ARM; local x = clamp(u + 1, 0, 1.999); local a = floor(x); x = x - a
  local h = g < 1 and slerp(FINGERS.push[a + 1], 0, FINGERS.push[a + 2], 0, x, H1, n); local p = g > 0 and slerp(FINGERS.pull[a + 1], 0, FINGERS.pull[a + 2], 0, x, H2, n)
  if h and p then h = slerp(h, 0, p, 0, g, F, n) else h = h or p end
  slerp(FINGERS.rim, 0, FINGERS.open, 0, smooth(s / .30), C, n); slerp(C, 0, h, 0, smooth((s - .66) / .34), D, n)
  for j = 1, 4 * n do Q[4 * ARM + j] = D[j] end
  return Q
end

local function axis(u, v)
  local x, z = tan(SHIFT[3] + SHIFT[4] * v), tan(SHIFT[1] + SHIFT[2] * u); local l = 1 / sqrt(x * x + 1 + z * z); return x * l, l, z * l
end

local function turnLever(m, u, v)                        -- the lever is modelled in neutral
  local ax, ay, az = axis(0, 0); local bx, by, bz = axis(u, v); local x, y, z, c = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx, ax * bx + ay * by + az * bz; local k = 1 / (1 + c)
  m.row1:set(c + x * x * k, z + x * y * k, -y + x * z * k, 0); m.row2:set(-z + x * y * k, c + y * y * k, x + y * z * k, 0); m.row3:set(y + x * z * k, -x + y * z * k, c + z * z * k, 0); m.row4:set(PIVOT[1], PIVOT[2], PIVOT[3], 1)
end

local bones, lever
local function find()
  local l = ac.findNodes('SHIFTER'); if #l > 0 then l:storeCurrentTransformation(); lever = l:at(1):getTransformationRaw() end
  local t = {}
  for i = 1, ALL do local n = ac.findNodes('?' .. NAMES[i]); if #n == 0 then return end; t[i] = n:at(1):getTransformationRaw() end
  bones = t
end

local GEAR = { [-1] = { -1, -1 }, [0] = { 0, 0 }, { 1, 1 }, { -1, 1 }, { 1, 0 }, { -1, 0 }, { 1, -1 } }
local up, down, knows, knowsDown = { 7500, 7500, 7600, 7600, 7600 }, { 0, 3000, 4600, 4600, 4600 }, { true, true }, { [3] = true, [4] = true, [5] = true }
local x, rate = 0, 0                                     -- way of the hand and its speed
local lu, lv = 0, 0                                      -- lever
local mu, mv = 0, 0                                      -- lever, smoothed
local hold, holdTo = 0, 0
local gear, revs, slope, peak, since, waited, still, quick, tired = nil, 0, 0, 0, 9, 0, 9, false, false
local from, fromPeak, fromRevs, fromSince = nil, 0, 0, 9    -- gear that was left last
local seek = 0
local quiet, asked, calm = {}, nil, 0                    -- places where a change looked due but this driver stays in gear; where the hand was called last
local function known(g, r) local p, d = car.position, car.look; for i = 1, #quiet do local q = quiet[i]; if q.g == g and (q.x - p.x) ^ 2 + (q.z - p.z) ^ 2 < r * r and q.dx * d.x + q.dz * d.z > .5 then return i end end end

local function step(a, b, d) return a < b and min(b, a + d) or max(b, a - d) end

function script.update(dt)
  local see = car.distanceToCamera < 40
  if not see then x, gear = 0, nil; return end
  if not bones or not lever then
    seek = seek - 1; if seek > 0 then return end; seek = 60; find(); if not lever then return end
  end
  local g, rpm, v = clamp(car.gear, -1, 5), car.rpm, car.speedKmh
  if dt > .2 then dt = .2 end
  if gear == nil then gear, revs, lu, lv = g, rpm, GEAR[g][1], GEAR[g][2]; mu, mv = lu, lv end

  if dt > 0 then
    -- engine speed and what the driver is about to do
    since, fromSince = since + dt, fromSince + dt; local k = 1 - math.exp(-dt / .12)
    if g ~= gear then
      if gear > 0 then from, fromPeak, fromRevs, fromSince = gear, max(peak, revs), revs, 0 end
      if g > 0 and from and fromSince < 1.5 then
        if g == from + 1 and fromPeak > 4000 then up[from] = up[from] + (fromPeak - up[from]) * .5; knows[from] = true
        elseif g == from - 1 and v > 15 then down[from] = down[from] + (fromRevs - down[from]) * .5; knowsDown[from] = true end
        from = nil
      end
      local i = gear > 0 and known(gear, 60); if i then table.remove(quiet, i) end
      gear, since, slope, peak, tired, waited, asked = g, 0, 0, 0, false, 0, nil
    else
      if since > .25 then slope = slope + ((rpm - revs) / dt - slope) * k end
      peak = max(rpm, peak - 2500 * dt)
    end
    revs = rpm
    local expect = false
    if g > 0 and v > 8 and since > .3 and abs(car.steer) < 130 then
      local lead = GO + WAIT
      if knows[g] and g < 5 and car.gas > .7 and slope > 60 then expect = (up[g] - rpm) / slope < lead and rpm > up[g] - 2600 end
      if knowsDown[g] and car.brake > .12 and slope < -200 then expect = expect or (rpm - down[g]) / -slope < lead - .12 end
      if car.gas > .7 and knows[g] and g < 5 and rpm > up[g] - 250 then expect = true end
    end
    if expect then
      if not asked then local p, d = car.position, car.look; asked = { x = p.x, z = p.z, dx = d.x, dz = d.z, g = g, mute = known(g, 40) } end; calm = 0
      if asked.mute then expect = false end
    elseif asked then
      calm = calm + dt; if calm > 1 then if not asked.mute then if #quiet > 19 then table.remove(quiet, 1) end; quiet[#quiet + 1] = asked end; asked = nil end
    end
    if expect then waited = waited + dt; if waited > PATIENCE then tired = true end elseif waited > 0 then waited = max(0, waited - 2 * dt); if waited == 0 then tired = false end end

    -- lever: through the middle row, corners rounded; it only moves while the hand is there
    local tu, tv = GEAR[g][1], GEAR[g][2]; if g == 0 then tv = since < .5 and lv or 0 end
    local off = abs(tu - lu) + abs(tv - lv) > .02; local shown = bones and car.isDriverVisible
    if off and (x > .985 or not shown) then
      if abs(tv - lv) > .02 and abs(lu) > .30 then lu = step(lu, 0, dt / .080) else lv = step(lv, tv, dt / .070); lu = step(lu, abs(tv - lv) > .5 and 0 or tu, dt / .080) end
      still = 0
    else still = still + dt end
    local f = 1 - math.exp(-dt / .022); mu, mv = mu + (lu - mu) * f, mv + (lv - mv) * f

    -- hand (clutch: 0 = pedal pressed)
    local clutch = car.clutch < .5 and g > 0 and v > 8 and since > .3 and not car.isAIControlled
    local want = off or clutch or expect and not tired or x > .5 and still < STAY
    if off and x < .985 then quick = true elseif x < .02 or x > .985 then quick = false end
    local to = want and 1 / ((quick or off or clutch) and FAST or GO) or -1 / BACK
    rate = rate + (to - rate) * (1 - math.exp(-dt / .035)); x = clamp(x + rate * dt, 0, 1); if x == 0 and rate < 0 or x == 1 and rate > 0 then rate = 0 end
    if x < .05 then holdTo = lu > .3 and 1 or lu < -.3 and 0 or (off and tu < 0 and 1 or 0); hold = holdTo
    elseif off and x > .9 and abs(tu - lu) > .5 then holdTo = tu < lu and 1 or 0 end
    hold = step(hold, holdTo, dt / .12)
  end

  turnLever(lever, mu, mv)
  if bones and car.isDriverVisible then                  -- always: the game itself would send the hand to the lever at high engine speed
    ac.updateDriverModel()
    local q = pose(car.steer, ease(x), smooth(hold), mu, mv)
    for i = 1, ALL do
      local j, m = 4 * i - 3, bones[i]; local a, b, c, d = q[j], q[j + 1], q[j + 2], q[j + 3]
      m.row1:set(1 - 2 * (b * b + c * c), 2 * (a * b + d * c), 2 * (a * c - d * b), 0); m.row2:set(2 * (a * b - d * c), 1 - 2 * (a * a + c * c), 2 * (b * c + d * a), 0)
      m.row3:set(2 * (a * c + d * b), 2 * (b * c - d * a), 1 - 2 * (a * a + b * b), 0); m.row4:set(PLACE[3 * i - 2], PLACE[3 * i - 1], PLACE[3 * i], 1)
    end
  end
end
'''


def num(a, d=4): return '{' + ','.join(('%.*f' % (d, q)).rstrip('0').rstrip('.').replace('-0.', '-.').replace('0.', '.', 1) if abs(q) < 1 and abs(q) > .5 * 10 ** -d else ('%.*f' % (d, q)).rstrip('0').rstrip('.') if abs(q) >= 1 else '0' for q in np.asarray(a, float).ravel()) + '}'


def write(path, T, chain):
    F = T['fingers']; three = lambda k: '{' + ', '.join(num(F['%s%d' % (k, u)]) for u in (-1, 0, 1)) + '}'
    data = ',\n  '.join(['{' + ','.join("'%s'" % k.split(':')[1] for k in chain) + '}', num(T['place'], 5), num(T['rim']), num(T['off']), '{ push = %s, pull = %s }' % (num(T['push']), num(T['pull'])), '{ push = %s, pull = %s }' % (num(T['near_push']), num(T['near_pull'])), '{ rim = %s, open = %s, push = %s, pull = %s }' % (num(F['rim']), num(F['open']), three('push'), three('pull'))])
    import driver as DR; path.write_text(LUA.replace('%(data)s', data).replace('%(lever)s', '%s, %s, %d' % (num(I.PIVOT, 5), num(I.SHIFT, 5), DR.STEPS)), encoding='utf-8')
