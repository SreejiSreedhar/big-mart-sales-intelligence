"""Independent fictional retail regression demonstration."""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

OUTLETS = ('Small store', 'Supermarket', 'Large supermarket')

def train_demo():
    rng = np.random.default_rng(42)
    price = rng.uniform(20, 250, 2000)
    visibility = rng.uniform(0, .2, 2000)
    outlet = rng.integers(0, 3, 2000)
    x = np.column_stack([price, visibility, np.eye(3)[outlet]])
    y = np.maximum(0, price * (4 + 3 * outlet) * (1 + visibility) + rng.normal(0, 220, 2000))
    a,b,c,d = train_test_split(x,y,test_size=.2,random_state=42)
    model = GradientBoostingRegressor(n_estimators=150,max_depth=3,random_state=42).fit(a,c)
    pred = np.maximum(0, model.predict(b))
    baseline = np.full(len(d), c.mean())
    return model, {'MAE':float(mean_absolute_error(d,pred)), 'RMSE':float(np.sqrt(mean_squared_error(d,pred))), 'R2':float(r2_score(d,pred)), 'Baseline RMSE':float(np.sqrt(mean_squared_error(d,baseline))), 'Training records':len(c), 'Holdout records':len(d)}

def predict_sales(model, price, visibility, outlet):
    if isinstance(price, (bool, np.bool_)) or isinstance(visibility, (bool, np.bool_)):
        raise ValueError('Numeric inputs required')
    try:
        price, visibility = float(price), float(visibility)
    except (TypeError, ValueError) as exc:
        raise ValueError('Numeric inputs required') from exc
    if not np.isfinite([price, visibility]).all() or not 20 <= price <= 250 or not 0 <= visibility <= .2:
        raise ValueError('Inputs outside fictional training ranges')
    if outlet not in OUTLETS:
        raise ValueError('Unknown outlet type')
    x = [[price, visibility, *[int(outlet == name) for name in OUTLETS]]]
    return max(0., float(model.predict(x)[0]))
