"""Robust additive freight pricing in log dollars per mile."""
import numpy as np
import pandas as pd


def city_coordinates(df):
    pairs = []
    for end in ("pickup", "delivery"):
        part = df[[end, end + "_lat", end + "_lon"]].copy()
        part.columns = ["city", "lat", "lon"]
        pairs.append(part)
    return pd.concat(pairs).groupby("city").median()


def lane(df):
    # Pool reversed routes so sparse pairs can share information.
    return pd.Series(["|".join(sorted(pair)) for pair in zip(df.pickup, df.delivery)],
                     index=df.index)


class FreightModel:
    def _features(self, df):
        miles = df.distance / 1000
        w = df.weight.abs().replace(0, np.nan).fillna(df.equipment.map(self.weights))
        w = w.fillna(self.default_weight) / 10000
        date = df.date.dt
        quarter_month = (date.month % 3 == 0).astype(float)
        progress = date.day / date.days_in_month
        market = df.get("market_index", pd.Series(np.nan, index=df.index))
        features = {
            "bias": np.ones(len(df)),
            "market": market.fillna(self.market) - 1,
            "log_miles": np.log(miles),
            "miles": miles,
            "weight": w,
            "trend": (df.date - self.start).dt.days / 365,
            "quarter_month": quarter_month,
            "quarter_ramp": quarter_month * progress**2,
            "month_progress": progress,
        }
        for knot in (.1, .2, .3, .45, .6, .8, 1., 1.3, 1.6, 2., 2.5, 2.8):
            features[f"miles_{knot}"] = (miles - knot).clip(lower=0)
        for knot in (1., 1.5, 2., 2.5, 3., 3.5, 4., 4.4):
            features[f"weight_{knot}"] = (w - knot).clip(lower=0)
        for day in range(1, 7):
            features[f"weekday_{day}"] = (date.dayofweek == day).astype(float)
        for kind in self.equipment[1:]:
            flag = df.equipment.eq(kind).astype(float)
            features[kind] = flag
            features[kind + "_quarter"] = flag * quarter_month
            features[kind + "_ramp"] = flag * features["quarter_ramp"]

        for end in ("pickup", "delivery"):
            for axis, center, scale in (("lat", 36, 8), ("lon", -92, 20)):
                col = end + "_" + axis
                coords = df[col] if col in df else df[end].map(self.coords[axis])
                features[col] = (coords.fillna(center) - center) / scale
        a, b = features["pickup_lat"], features["pickup_lon"]
        c, d = features["delivery_lat"], features["delivery_lon"]
        features.update(lat_sq=a*a+c*c, lon_sq=b*b+d*d, lat_lon=a*b+c*d,
                        lat_gap=abs(a-c), lon_gap=abs(b-d), lat_pair=a*c, lon_pair=b*d)
        # One common city effect, regardless of which end the city occupies.
        cities = sum(pd.get_dummies(df[end], dtype=float).reindex(
            columns=self.coords.index, fill_value=0) for end in ("pickup", "delivery"))
        return pd.concat([pd.DataFrame(features, index=df.index),
                          cities.add_prefix("city_")], axis=1)

    def fit(self, df):
        self.start = df.date.min()
        self.coords = city_coordinates(df)
        self.equipment = sorted(df.equipment.unique())
        weight = df.weight.abs().replace(0, np.nan)
        self.weights = weight.groupby(df.equipment).median()
        self.default_weight = weight.median()
        self.market = df.loc[df.date > df.date.max() - pd.Timedelta(days=28),
                             "market_index"].median()
        frame = self._features(df)
        x = frame.to_numpy(dtype=float)
        y = np.log(df.posted_rate / df.distance).to_numpy()
        penalty = np.diag(np.where(frame.columns.str.startswith("city_"), 15., .01))
        # Huber loss via iteratively reweighted ridge regression.
        weights = np.ones(len(y))
        for _ in range(6):
            xtw = x.T * weights
            self.coef = np.linalg.solve(xtw @ x + penalty, xtw @ y)
            residual = y - x @ self.coef
            weights = .03 / np.maximum(.03, np.abs(residual))
        # Shrink route adjustments toward zero for infrequent pairs.
        groups = pd.Series(residual.clip(-.04, .04), index=df.index).groupby(lane(df))
        self.adjustment = groups.sum() / (groups.size() + 4)
        return self

    def predict(self, df):
        base = self._features(df).to_numpy(dtype=float) @ self.coef
        correction = lane(df).map(self.adjustment).fillna(0).to_numpy()
        return df.distance.to_numpy() * np.exp(base + correction)
