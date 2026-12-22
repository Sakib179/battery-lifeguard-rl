"""Voltage-aware shrinkage of causal trajectory forecasts for constant-rate cells."""
from pathlib import Path
import numpy as np
import pandas as pd
from . import trend32 as base


def source_anchor():
    path = Path(__file__).resolve().parents[2]/"reports/lifeguard_rul_charge_features_results/eol_audit.csv"
    source = pd.read_csv(path)
    y = source.loc[source.charge_rate_c.eq(2), "observed_eol_cycle"].dropna()
    if len(y) != 7:
        raise ValueError("Missing verified XJTU 2C lifetimes")
    return float(y.median())


class Model(base.Forecaster):
    """A source lifetime prior, robust local rate, and optional reference trajectories.

    All rate and voltage factors are exploratory priors for the rate shift.
    This method requires historical measured capacity, not just charge data.
    """
    def __init__(self, histories, *, anchor=None):
        super().__init__(histories)
        # XJTU validation supplies a training-fold median to exclude test lifetimes.
        self.anchor = source_anchor() if anchor is None else float(anchor)
        if not np.isfinite(self.anchor) or self.anchor <= 0:
            raise ValueError("Need a positive source lifetime")
        self._markers = {}
        self._curves = {}
        self._early_shift = {}

    def characteristics(self,cell):
        if cell not in self._markers:
            frame = self.histories[cell]
            early = frame.loc[(frame.raw_cycle < 50) & (frame.raw_cycle >= 10)]
            if len(early)<10:
                raise ValueError("Need ten early records")
            self._markers[cell] = early[["charge_C","v_end","v0","qcv","tcv","rest299","dc390"]].median().values
        return self._markers[cell]

    def recovery(self,cell):
        if cell not in self._early_shift:
            a=self.histories[cell]
            d=a.loc[a.raw_cycle<50,"dc390"]
            self._early_shift[cell] = d.tail(10).median()-d.head(10).median()
        return self._early_shift[cell]

    def sensors(self,cell):
        if cell not in self._curves:
            # Trailing medians on each battery, indexed by the last completed cycle.
            f=self.histories[cell]
            self._curves[cell] = (f.raw_cycle.to_numpy(),
                f[["tcv"]].rolling(10,min_periods=1).median().to_numpy())
        return self._curves[cell]

    def observed(self,cell,cycle):
        x,curves=self.sensors(cell)
        return curves[np.searchsorted(x,cycle,side="right")-1]

    def predict(self, support, queries, *, limit=True, guard=True):
        queries=list(queries)
        if not queries:
            return np.array([])
        if any(t<50 or c in support for c,t in queries):
            raise ValueError("Need disjoint queries from cycle 50")
        states = [self._prefix(q) for q in queries]
        level, initial, rate = np.array([s[1] for s in states]).T
        age = np.array([s[0] for s in states])
        gap = np.array([t for c,t in queries])-age
        margin = np.maximum(level-80.,0.)
        frac = np.clip(margin/np.maximum(initial-80.,1.),0.,1.)
        markers = np.stack([self.characteristics(c) for c,t in queries])
        current, high, low, _, taper, rest, dc = markers.T
        reserve = np.clip((initial-80.)/20.,.25,1.)
        # Nominal reserve, charge-rate scaling and voltage stress provide a
        # weak initial lifetime prior. These are assumptions, not measured laws.
        voltage = np.maximum(high-4.2,0.) + .5*np.maximum(3.25-low,0.)
        stress = 2**np.clip(voltage/.1,0.,2.)
        life = self.anchor*np.sqrt(2./current)*reserve/stress
        prior = np.maximum(life-age,0.)
        local = np.array([s[-1] for s in states])
        # When the threshold is close or the observed wear is steep,
        # trust the measured slope rather than the original age prior.
        trust = np.minimum(1.,local/100.)*np.sqrt(frac)*np.exp(-age/600.)
        trust *= np.minimum(1.,2*local/np.maximum(1.,prior))
        zero = local + trust*(prior-local)
        # Rapid loss relative to the initial reserve weakens the lifetime
        # prior. Prefer a tangent from the recent trajectory in that regime.
        tangent = margin / rate
        rapid = np.clip((rate-.05)/.04,0.,1.)
        observed_rate = np.maximum(0., (initial-level)/age)
        accumulated = np.clip((observed_rate-.06)/.04,0.,1.)
        recent_risk = np.minimum(rapid, np.clip((age-50.)/50.,0.,1.))
        zero += np.maximum(accumulated,recent_risk)*(tangent-zero)
        if not support:
            # Post-audit safeguard for a transient capacity rebound.
            # Keep the original forecast available for the frozen evaluation.
            if guard:
                zero = np.minimum(zero,2.*margin/np.maximum(.005,observed_rate))
            return np.maximum(0.,zero-gap)
        refs = tuple(support.items())
        weights = np.stack([self.characteristics(c) for c in support])
        sig = np.stack([s[2] for s in states])
        reference = np.stack([self._reference(r)[2] for r in refs])
        distance = (base._stress(reference)-base._stress(sig)[:,None])/.05
        same = np.exp(-.5*distance**2)
        # Normalize source and query markers on the calibration batteries only.
        def features(a,b):
            return np.column_stack([a[:,3],a[:,4],a[:,5],a[:,6],b[:,3]])
        x,y = features(markers,sig),features(weights,reference)
        spread = np.maximum(y.std(axis=0),[.15,40.,.0005,.2,.05])
        z = (x[:,None,:]-y)/spread
        score = np.mean(np.minimum(z**2,9.),axis=-1)
        w = same*np.exp(-.5*score)
        duration = np.array([[self._match(q,r) for r in refs] for q in queries])
        # At low relaxation, an early drop in CV charge can indicate a
        # reduction in polarization. When relaxation is substantial, use
        # relaxed voltage instead. Dampen the score outside supported ranges.
        relaxation = np.clip((high-rest-.005)/.010,0.,1.)
        cv_relief = (reference[:,3]-sig[:,None,3])/.5
        voltage_relief = (rest[:,None]-weights[:,5])/.003
        relief = (1.-relaxation[:,None])*cv_relief + relaxation[:,None]*voltage_relief
        # Shrink unstable rate ratios toward equivalent positions on the
        # peers' curves during formation.
        baseline = np.maximum(np.array(list(support.values()))-age[:,None],0.)
        duration += .55*frac[:,None]**2*(baseline-duration)
        # A deeper initial voltage window can shift both absolute taper
        # lengths. Rely more on the within-cell change than its offset.
        taper_diff = (weights[:,4]-taper[:,None])/500.
        dc_diff = (dc[:,None]-weights[:,6])/.8
        offset = np.clip(.6*taper_diff + .2*dc_diff,-.35,.35)
        recovery = np.clip(relief,-.6,.6)
        # Combine independent evidence of early change during charging
        # and under load. Use only the interval before cycle 50.
        discharge = np.array([self.recovery(c) for c,_ in queries])
        load_ref = np.array([self.recovery(c) for c in support])
        load_delta = np.clip((discharge[:,None]-load_ref)/.5,-.6,.6)
        recovery += .5*(load_delta-recovery)*(1.-relaxation[:,None])
        # Penalize simultaneous evidence of rising polarization.
        correction = .5*recovery + frac[:,None]**3*np.minimum(offset,0.)*np.clip(1.+3.*recovery,0.,1.)
        duration *= np.exp(np.minimum(1.,duration/150.)*correction)
        peer = (w*duration).sum(1)/np.maximum(w.sum(1),1e-12)
        # Correct for headroom at the same age, with an impedance proxy
        # derived from current taper time. Use the remaining effective
        # fade of each known curve to convert capacity to time.
        ref_level = np.column_stack([np.interp(age,*self._reference(r)[:2]) for r in refs])
        query_taper = np.array([self.observed(c,t-1)[0] for c,t in queries])
        ref_taper = np.column_stack([self.observed(c,age)[:,0] for c in support])
        future_rate = (ref_level-80.)/np.maximum(baseline,1.)
        future_rate = np.where(baseline>=20.,future_rate,rate[:,None])
        empiric = baseline + (level[:,None]-ref_level)/np.maximum(.015,future_rate)
        empiric = np.maximum(0.,empiric)
        drift = (ref_taper-query_taper[:,None])/500.
        start = np.clip(voltage_relief,-.6,.6)
        correction = np.clip(.65*drift+.4*start,-.4,.4)
        empiric *= np.exp(correction)
        # After a reference crosses, local kinetics are more useful.
        empiric = np.where(baseline>0.,empiric,local[:,None])
        matched = (w*empiric).sum(1)/np.maximum(w.sum(1),1.e-12)
        retain = relaxation*np.minimum(1.,peer/60.)
        peer += retain*(matched-peer)
        trust_peer = np.minimum(1.,same.sum(1)/1.5)*np.minimum(1.,local/80.)
        trust_peer *= 1.-.25*frac**3*(1.-relaxation)
        adapted = np.maximum(0.,zero+trust_peer*(peer-zero)-gap)
        extrapolated = super().predict(support,queries)
        # A homogeneous support set gives little evidence for estimating
        # lifetime shifts. Fast decline also favors direct state matching.
        times = np.array(list(support.values()))
        diversity = np.clip((times.std()/times.mean()-.05)/.05,0.,1.)
        weight = (1.-(1.-diversity)*np.minimum(1.,same.sum(1)/2.))*(1.-rapid)
        blended = extrapolated+weight*(adapted-extrapolated)
        # With very similar lifetimes, constrain shifts relative to
        # the observed spread. Only apply to a matching voltage window.
        if not limit:
            return blended
        center = np.maximum(0., times.mean()-age-gap)
        width = np.maximum(.05*times.mean(),2*times.std())
        bounded = np.clip(blended,center-width,center+width)
        confidence = np.clip((.12-times.std()/times.mean())/.07,0.,1.)
        match = np.exp(-.5*((high[:,None]-weights[:,1])/.03)**2)
        match *= np.exp(-.5*((low[:,None]-weights[:,2])/.10)**2)
        return blended+confidence*np.minimum(1.,match.sum(1))*(bounded-blended)


class Ensemble(Model):
    """Combine the reference model, speed matching and the independent prior.

    This exploratory extension was designed after evaluating all four
    initial cohorts. Gates depend only on support lifetimes and early signals.
    """
    def __init__(self, histories, *, anchor=None):
        super().__init__(histories, anchor=anchor)
        self.bank = None

    def forecast(self, support, queries, *, aligned=None, zero=None):
        from .peers32 import SpeedBank
        queries = list(queries)
        if not support or not queries:
            return self.predict({},queries)
        if any(c in support or t < 50 for c,t in queries):
            raise ValueError('Disjoint batteries and cycle >= 50 required')
        if aligned is None:
            aligned = self.predict(support,queries)
        lives = np.array(list(support.values()))
        cv = lives.std()/lives.mean()
        concentrated = np.clip((.10-cv)/.05,0.,1.)
        dispersed = .5*np.clip((cv-.20)/.10,0.,1.)
        result = aligned.copy()
        if concentrated:
            if self.bank is None:
                self.bank = SpeedBank(self.histories)
            # Apply shrinkage only within a represented voltage window.
            v = np.stack([self.characteristics(c)[1:3] for c,_ in queries])
            w = np.stack([self.characteristics(c)[1:3] for c in support])
            distance = ((v[:,None,:]-w)/[.05,.12])**2
            covered = distance.sum(axis=-1).min(axis=1) <= 1.
            if covered.any():
                chosen = [q for q,ok in zip(queries,covered) if ok]
                speed = self.bank.predict(support, chosen)
                center = np.maximum(lives.mean()-np.array([t for _,t in chosen]),0.)
                result[covered] += concentrated*(.5*(speed+center)-result[covered])
        if dispersed:
            if zero is None:
                zero = self.predict({},queries)
            result += dispersed*(zero-result)
        return result
