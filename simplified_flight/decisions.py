"""Sequential value of information using a joint empirical distribution.

One row represents one compatible independent record, including paired
outcomes where available. Repeated ticks, limbs and controls of one run
are not independent rows. No prior is manufactured for a missing outcome.
All losses are in the same declared units (normally elapsed nanoseconds).
"""
from dataclasses import dataclass
from fractions import Fraction
from collections import defaultdict


@dataclass(frozen=True)
class Choice:
    action: str | None
    next_observation: str | None
    support: int
    risk: Fraction | None
    risk_after: Fraction | None
    perfect_information: Fraction | None
    reason: str


def _nonnegative(x):
    if isinstance(x,bool) or not isinstance(x,(int,Fraction)) or x<0:
        raise ValueError('cost must be a nonnegative integer or exact fraction')
    return x


class Decisions:
    """Update by conditioning on outcomes available at decision time.

    Every input row consists of (independent source, loss by action,
    measurement by name). A measurement is a joint pair (observable,
    total incremental cost), or (observable, cost, remaining losses)
    if a probe also performs useful work such as a reusable conversion.
    The latter must exclude sunk costs. One-step lookahead is explicit.
    """

    def __init__(self, rows, *, history=()):
        self.rows = tuple(rows)
        self.history = tuple(history)
        keys = set()
        for source,loss,meas in self.rows:
            if not source or source in keys or not loss:
                raise ValueError('duplicate experimental unit or no action')
            keys.add(source)
            for v in loss.values():
                _nonnegative(v)
            for item in meas.values():
                if len(item) not in (2,3):
                    raise ValueError('observation, cost and optional continuation expected')
                hash(item[0])
                _nonnegative(item[1])
                if len(item)==3:
                    if set(item[2])!=set(loss):
                        raise ValueError('changed feasible actions')
                    for v in item[2].values():
                        _nonnegative(v)

    def condition(self, test, outcome):
        if test in self.history or any(test not in r[2] for r in self.rows):
            raise ValueError('unknown or repeated observation')
        kept = []
        for source,loss,meas in self.rows:
            obs,*rest = meas[test]
            if obs==outcome:
                remaining = {k:v for k,v in meas.items() if k!=test}
                if len(rest)>1:
                    # The setup has changed. Other pre-setup costs cannot be reused.
                    remaining = {}
                kept.append((source, rest[1] if len(rest)>1 else loss, remaining))
        return Decisions(kept,history=self.history+(test,))

    def choose(self, *, feasible=None, max_increment=None, preferred=None):
        if max_increment is not None:
            _nonnegative(max_increment)
        n = len(self.rows)
        if not n:
            return Choice(None,None,0,None,None,None,'outside observed support')
        actions = set.intersection(*(set(r[1]) for r in self.rows))
        if feasible is not None:
            actions.intersection_update(feasible)
        if not actions:
            return Choice(None,None,n,None,None,None,'no common measured action')
        ordered = sorted(actions,key=lambda a:(a!=preferred,a))
        totals = {a:sum(loss[a] for _,loss,_ in self.rows) for a in ordered}
        best = min(totals,key=totals.get)
        now = totals[best]
        oracle = sum(min(loss[a] for a in actions) for _,loss,_ in self.rows)
        trials = set.intersection(*(set(r[2]) for r in self.rows)).difference(self.history)
        picked,future = None,now
        for test in sorted(trials):
            records = [r[2][test] for r in self.rows]
            if max_increment is not None and any(r[1]>max_increment for r in records):
                continue
            cost = sum(r[1] for r in records)
            if cost>=future or (cost+oracle>=future and all(len(r)==2 for r in records)):
                continue
            by_outcome = defaultdict(list)
            for (_,loss,_),item in zip(self.rows,records):
                by_outcome[item[0]].append(item[2] if len(item)==3 else loss)
            # Sum posterior Bayes risks times their empirical predictive
            # counts. No information about the actual outcome is used here.
            total = cost+sum(min(sum(l[a] for l in group) for a in actions)
                             for group in by_outcome.values())
            if total<future:
                picked,future=test,total
        return Choice(best,picked,n,Fraction(now,n),Fraction(future,n),
                      Fraction(now-oracle,n),'valuable next observation' if picked
                      else 'no supported observation lowers expected cost')
