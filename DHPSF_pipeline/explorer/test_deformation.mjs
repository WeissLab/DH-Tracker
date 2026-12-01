import assert from 'node:assert/strict';
import test from 'node:test';
import { applyFilters, buildDataset, buildDrift, setCoords } from './static/js/data.js';
import { tracksInRoi } from './static/js/movie.js';
import { S } from './static/js/state.js';
import { gather, medianPlane, peakFrameSteps, surfaceTiltDeg } from './static/js/deform.js';
import { condition, fitHyper } from './static/js/gp.js';
import { displacementVariance, referenceVariances } from './static/js/kalman.js';

test('displacement variance agrees with dense Gaussian conditioning on both sides of a reference', () => {
  // Independent square-root conditioning of the full six-frame position distribution. Two frames are missing.
  const R = [.03, NaN, .5, .04, NaN, .2];
  const fixtures = [
    [[1, 0, .12, 0, 0], [.05600208632155, .10330421176164, .07662537488590, 0, .08969878732560, .11879514930239]],
    [[.7, .3, .06, .008, 25], [.06124116041927, .07474980402011, .05448444361691, 0, .06521786211423, .09088939875766]],
    [[1, 1, .03, .01, .55], [.05415294834945, .04759121970111, .02921188510518, 0, .03887047302730, .09642210162532]],
  ];
  for (const [[a,b,q00,q11,initial], expected] of fixtures) {
    const model = { a,b,q00,q11,initial };
    const V = displacementVariance(R, 3, model);
    assert.ok(V.every((v,t) => Math.abs(v-expected[t]) < 1e-13));
    for (const t of [0, 2, 5]) assert.ok(Math.abs(V[t]-displacementVariance(R, t, model)[3]) < 1e-13);
    assert.equal(displacementVariance(R, 1, model), null);
  }
  // Almost stationary positions: summing two order-one marginals loses this difference to roundoff.
  const tiny = displacementVariance([1, NaN, NaN, 1], 3, { a:1, b:0, q00:1e-20, q11:0, initial:0 });
  assert.ok(Math.abs(tiny[0]/3e-20 - 1) < 1e-14);
});

test('movie covariance uses full fitted tracks, original error factors and physical pixel units', () => {
  const input = {
    frame_number: [6, 2, 5, 3, 8], track_number: [1, 1, 1, 1, 1],
    xMean: [5,5,5,5,5], x1:[4,4,4,4,4], x2:[6,6,6,6,6], yMean:[3,3,3,3,3], y1:[2,2,2,2,2], y2:[4,4,4,4,4],
    zMicrons:[2,2,2,2,2], pMoving: [.5,.5,.1,.8,null], xPrecisionPx:[.6,.2,null,.4,.8],
    refDx:[0,0,0,0,null], refDy:[0,0,0,0,null], refDz:[0,0,0,0,null],
    refSdX:[.1,.1,.1,.1,null], refSdY:[.1,.1,.1,.1,null], refSdZ:[.2,.2,.2,.2,null],
  };
  const model = { a:1,b:1,q00:.03,q11:.01,initial:.55,errorScale:[2,1,3],pixelSize:.5,count:4 };
  const ds = buildDataset({ n:5, columns:Object.keys(input), data:input, refinement_models:{1:model} },8);
  const V = referenceVariances(ds, 5, .25);
  const expected = displacementVariance([.2**2,.4**2,NaN,.4**2,.6**2],3,model);
  assert.ok(Math.abs(V[0][0] - expected[4]*.25) < 1e-14);
  const z = displacementVariance([.09,.09,NaN,.09,.09],3,model);
  assert.ok(Math.abs(V[2][1] - z[0]) < 1e-14);
  assert.ok(V.every(v => Number.isNaN(v[4])));
  assert.equal(referenceVariances(ds,5,.25), V);
  assert.equal(referenceVariances({...ds,refinementModels:null},5,.25), null);
});

test('a saved ROI selects its original frame and coordinate system after a change of view', () => {
  const data = {
    frame_number: [1, 2, 1, 2], track_number: [1, 1, 2, 2],
    xMean: [10, 30, 30, 10], x1: [9, 29, 29, 9], x2: [11, 31, 31, 11],
    yMean: [8, 8, 8, 8], y1: [7, 7, 7, 7], y2: [9, 9, 9, 9], zMicrons: [0, 0, 0, 0],
  };
  const previous = { ds: S.ds, F: S.F, drift: S.drift, frame: S.frame, stab: S.stab };
  try {
    S.ds = buildDataset({ n: 4, columns: Object.keys(data), data }, 2);
    S.drift = buildDrift({ frame_number: [1, 2], dx: [4, -3], dy: [0, 0], dz: [0, 0], dzRaw: [0, 0] });
    S.stab = true;
    setCoords(S.ds, { xy: true }, S.drift);
    S.frame = 2;
    S.F = applyFilters(S.ds, { minLen: 1, fStart: 1, fEnd: 2 });
    const roi = { frame: 1, stabilized: false, type: 'rect', pts: [[9, 7], [11, 9]] };
    assert.deepEqual([...tracksInRoi(roi, 'current')], [1]);
    assert.deepEqual([...tracksInRoi(roi, 'any')], [1, 2]);
  } finally { Object.assign(S, previous); }
});

test('filtered moving counts respect the full track decision in legacy rounded files', () => {
  const data = {
    frame_number: [1, 2, 3, 4], track_number: [1, 1, 1, 1],
    xMean: [2, 3, 4, 5], x1: [1, 2, 3, 4], x2: [3, 4, 5, 6],
    yMean: [3, 3, 3, 3], y1: [2, 2, 2, 2], y2: [4, 4, 4, 4], zMicrons: [0, 0, 0, 0],
    motionClass: [2, 2, 2, 2], framesMoving: [2, 2, 2, 2], pMoving: [.1, .5, .5, .9],
  };
  function count(end) {
    const ds = buildDataset({ n: 4, columns: Object.keys(data), data }, 4);
    const s = applyFilters(ds, { minLen: 1, fStart: 1, fEnd: end }).stats[0];
    return [s.moving, s.movingMax ?? s.moving];
  }
  assert.deepEqual(count(4), [2, 2]);
  assert.deepEqual(count(2), [0, 1]);
  data.pMoving[2] = .4;
  assert.deepEqual(count(2), [1, 1]);
  data.pMoving[1] = .5000000000000001;
  assert.deepEqual(count(2), [1, 1]);
  data.pMoving.fill(null);
  assert.ok(Number.isNaN(count(4)[0]));
});

test('surface tilt includes the initial plane and both deformed tangents', () => {
  const P = [];
  for (let x = 0; x < 5; x++) for (let y = 0; y < 4; y++) P.push(x, y, 2 + x / 4 - y / 8);
  const plane = medianPlane(P);
  const g = Array.from({ length: 9 }, () => [0]);
  const degrees = radians => radians * 180 / Math.PI;
  const expectAngle = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-10, String(actual));
  expectAngle(surfaceTiltDeg(g, 0, plane), degrees(Math.atan(Math.hypot(.25, -.125))));
  const flat = { dx: 0, dy: 0 };
  g[0][0] = g[6][0] = 1;  // x doubles and height rises one unit per original x
  expectAngle(surfaceTiltDeg(g, 0, flat), degrees(Math.atan(.5)));
  g[0][0] = -1;
  expectAngle(surfaceTiltDeg(g, 0, flat), 90);
  g[6][0] = 0;
  assert.ok(Number.isNaN(surfaceTiltDeg(g, 0, flat)));  // sheet collapsed to a line
  g[0][0] = 0;
  g[8][0] = 2;  // z triples, including the change in z along the reference plane
  expectAngle(surfaceTiltDeg(g, 0, plane), degrees(Math.atan(3 * Math.hypot(.25, -.125))));
});

test('a one-frame indentation between sampled playback frames is used for the spatial fit', () => {
  const fields = ['frame_number', 'track_number', 'xMean', 'x1', 'x2', 'yMean', 'y1', 'y2', 'zMicrons'];
  const data = Object.fromEntries(fields.map(name => [name, []]));
  for (let f = 1; f <= 241; f++) for (let k = 1; k <= 12; k++) {
    const values = [f, k, k, k-1, k+1, 1, 0, 2, f === 100 ? -5 : f === 241 ? -2 : 0];
    fields.forEach((name, j) => data[name].push(values[j]));
  }
  const ds = buildDataset({ n: data.frame_number.length, columns: fields, data }, 241);
  function peak(end) {
    const F = applyFilters(ds, { minLen: 1, fStart: 1, fEnd: end });
    const it = peakFrameSteps(ds, F, ds, .5, 1);
    let r;
    do { r = it.next(); } while (!r.done);
    return r.value;
  }
  assert.equal(peak(241), 100);
  assert.equal(peak(99), 2);  // all displacements tied, choose the earliest eligible frame
});

test('repeated positions retain their noise weights and use the spacing between distinct sites', () => {
  const positions = [];
  for (let i = 0; i < 8; i++) positions.push(i, 0, 0, i, 0, 0);
  const P = Float64Array.from(positions);
  const U = [1, 2, 3].map(value => new Float64Array(16).fill(value));
  const V = U.map(() => new Float64Array(16).fill(0.02));
  const fit = fitHyper(P, U, V);
  assert.equal(fit.nn, 1);
  const prediction = condition(P, U, V, fit.ell, fit.s2)(P, true);
  for (let axis = 0; axis < 3; axis++) {
    assert.ok(prediction.u[axis].every(value => Math.abs(value - axis - 1) < 1e-10));
  }
  assert.equal(fitHyper(new Float64Array(P.length), U, V), null);
});

test('deformation weights follow the available Kalman or measured precision for each axis', () => {
  const data = {
    frame_number: [1, 2, 3], track_number: [1, 1, 1],
    xMean: [10, 10, 10], x1: [9, 9, 9], x2: [11, 11, 11],
    yMean: [20, 20, 20], y1: [19, 19, 19], y2: [21, 21, 21], zMicrons: [2, 2, 2],
    refDx: [0.5, null, null], refDy: [null, 1, null], refDz: [-1, null, null],
    refSdX: [0.01, null, 0.01], refSdY: [null, 0.02, null], refSdZ: [0, null, null],
    xPrecisionPx: [0.04, 0.25, null], yPrecisionPx: [0.18, 0.11, -1], zPrecisionUm: [1.4, 0.8, null],
  };
  const ds = buildDataset({ n: 3, columns: Object.keys(data), data }, 3);
  setCoords(ds, { refined: true }, null);
  assert.deepEqual([...ds.X], [10.5, 10, 10]);
  assert.deepEqual([...ds.Y], [20, 21, 20]);
  assert.deepEqual([...ds.Z], [1, 2, 2]);
  assert.deepEqual([...ds.sdX], [0.01, 0.25, 0.1]);
  assert.deepEqual([...ds.sdY], [0.18, 0.02, 0.1]);
  assert.deepEqual([...ds.sdZ], [1.4, 0.8, 0.5]);
  setCoords(ds, { refined: false }, null);
  assert.deepEqual([...ds.X], data.xMean);
  assert.deepEqual([...ds.sdX], [0.04, 0.25, 0.1]);
});

test('a reference frame has zero displacement error even at coincident bead positions', () => {
  const fields = ['frame_number','track_number','xMean','x1','x2','yMean','y1','y2','zMicrons'];
  const data = Object.fromEntries(fields.map(k => [k, []]));
  for (const f of [1, 2]) for (let k = 0; k < 10; k++) {
    const x = 4 + Math.floor(k/2), y = 6;
    [f,k+1,x,x-1,x+1,y,y-1,y+1,3].forEach((v,j) => data[fields[j]].push(v));
  }
  const prev = { ds: S.ds, F: S.F, drift: S.drift };
  try {
    S.ds = buildDataset({ n: 20, columns: fields, data }, 2);
    S.F = applyFilters(S.ds, { minLen: 1, fStart: 1, fEnd: 2 });
    S.drift = null;
    const ref = gather(1, 1), next = gather(1, 2);
    assert.equal(ref.n, 10);
    assert.ok(ref.V.every(a => a.every(v => v === 0)));
    assert.ok(next.V.every(a => a.every(v => v > 0)));
    const h = fitHyper(ref.P, ref.U, ref.V);
    assert.deepEqual(h.s2, [0, 0, 0]);
    const pred = condition(ref.P, ref.U, ref.V, h.ell, h.s2)(ref.P, true);
    assert.ok([...pred.u, ...pred.grad].every(a => a.every(v => v === 0)));
    assert.ok(pred.density.every(v => v >= 2));
  } finally { Object.assign(S, prev); }
});
