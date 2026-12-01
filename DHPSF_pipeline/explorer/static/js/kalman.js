// Posterior variance of a bead's displacement from a chosen frame. New fits save the exact
// one-frame dynamics and error scales used by track_analysis.py. All state covariances are in
// physical units. A state contains position and the directed velocity or confinement centre.

// Symmetric matrices use [xx, xh, hh]; general matrices use row-major order.
function transform([a, b, c, d], [x, y, z]) {
  return [a*a*x + 2*a*b*y + b*b*z, a*c*x + (a*d + b*c)*y + b*d*z, c*c*x + 2*c*d*y + d*d*z];
}
function add(A, B) { return [A[0]+B[0], A[1]+B[1], A[2]+B[2]]; }
function quadratic(a, b, [x, y, z]) { return a*a*x + 2*a*b*y + b*b*z; }

export function displacementVariance(observations, reference, { a, b, q00, q11, initial }) {
  const n = observations.length;
  if (!n || reference < 0 || reference >= n || !Number.isFinite(observations[reference])) return null;
  const gain = [], residual = [], posterior = new Array(n);
  let state = [observations[0], 0, initial], det = observations[0]*initial;
  for (let t = 1; t < n; t++) {
    const [x, y, h] = state;
    const ph = a*y + b*h, projected = a*a*x + 2*a*b*y + b*b*h;
    const px = projected + q00, hh = h + q11;
    // det(F P F' + Q) without subtracting nearly equal position/hidden covariance products.
    const determinant = a*a*det + q00*hh + q11*projected;
    let J;
    if (hh === 0 && px > 0) J = [a*x/px, 0, 0, 0];  // Brownian position only
    else if (determinant > 0) {
      J = [(a*det + (a*x+b*y)*q11)/determinant, (y*q00-a*b*det)/determinant,
           ph*q11/determinant, (a*a*det+h*q00)/determinant];
    } else return null;
    const [j00, j01, j10, j11] = J;
    // x_t | x_(t+1), observations up to t = J x_(t+1) + independent residual.
    // Joseph form retains the tiny process variance of nearly stationary beads.
    const IminusJF = [1-j00*a, -j00*b-j01, -j10*a, 1-j10*b-j11];
    residual.push(add(transform(IminusJF, state), transform(J, [q00, 0, q11])));
    gain.push(J);
    const R = observations[t];
    if (Number.isFinite(R)) {
      const sum = px+R;
      state = [px*(R/sum), ph*(R/sum), (determinant+R*hh)/sum];
      det = determinant*(R/sum);
    } else { state = [px, ph, hh]; det = determinant; }
  }
  posterior[n-1] = state;
  for (let t = n-2; t >= reference; t--) posterior[t] = add(residual[t], transform(gain[t], posterior[t+1]));

  const variance = new Float64Array(n);
  // Earlier target: propagate its full conditional distribution given the reference state.
  let G = [1, 0, 0, 1], W = [0, 0, 0];
  for (let t = reference-1; t >= 0; t--) {
    const J = gain[t], [j, k, l, m] = J, [p, q, r, s] = G;
    W = add(residual[t], transform(J, W));
    G = [j*p+k*r, j*q+k*s, l*p+m*r, l*q+m*s];
    variance[t] = Math.max(0, W[0] + quadratic(G[0]-1, G[1], posterior[reference]));
  }
  // Later target: propagate just the reference-position row conditional on this target.
  let u = 1, v = 0, noise = 0;
  for (let t = reference+1; t < n; t++) {
    const [j, k, l, m] = gain[t-1];
    noise += quadratic(u, v, residual[t-1]);
    [u, v] = [u*j+v*l, u*k+v*m];
    variance[t] = Math.max(0, noise + quadratic(u-1, v, posterior[t]));
  }
  return variance;
}

// Read the same observations as the fit, including frames hidden by the current display filters.
// Absent/invalid input precisions used that track's median, or 0.1 µm when the whole axis lacked one.
const cache = new WeakMap();
export function referenceVariances(ds, reference, pixelSize) {
  if (!ds.refinementModels) return null;
  const previous = cache.get(ds);
  if (previous?.reference === reference && previous.pixelSize === pixelSize) return previous.axes;
  const axes = Array.from({ length: 3 }, () => new Float64Array(ds.n).fill(NaN));
  const precision = [ds.cols.xPrecisionPx, ds.cols.yPrecisionPx, ds.cols.zPrecisionUm];
  for (let k = 0; k < ds.ids.length; k++) {
    const model = ds.refinementModels[ds.ids[k]];
    if (!model) continue;
    const rows = ds.trackRows[k].filter(i => Number.isFinite(ds.cols.pMoving?.[i]));
    if (!rows.length || rows.length !== model.count || !rows.some(i => ds.frame[i] === reference)) continue;
    const first = ds.frame[rows[0]], span = ds.frame[rows[rows.length-1]]-first+1;
    for (let axis = 0; axis < 3; axis++) {
      const unit = axis < 2 ? model.pixelSize : 1;
      const sd = Array.from(rows, i => (precision[axis]?.[i] ?? NaN)*unit);
      const valid = sd.filter(x => Number.isFinite(x) && x > 0).sort((x,y) => x-y);
      const middle = Math.floor(valid.length/2);
      const fallback = valid.length ? (valid[middle] + valid[Math.floor((valid.length-1)/2)])/2 : 0.1;
      const obs = new Float64Array(span).fill(NaN);
      rows.forEach((r, i) => {
        const s = Number.isFinite(sd[i]) && sd[i] > 0 ? sd[i] : fallback;
        obs[ds.frame[r]-first] = (s*model.errorScale[axis])**2;
      });
      const V = displacementVariance(obs, reference-first, model);
      const toDisplay = axis < 2 ? (pixelSize/model.pixelSize)**2 : 1;
      if (V) for (const r of rows) axes[axis][r] = V[ds.frame[r]-first]*toDisplay;
    }
  }
  cache.set(ds, { reference, pixelSize, axes });
  return axes;
}
