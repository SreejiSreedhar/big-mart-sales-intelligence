from pathlib import Path
import json
import pandas as pd
import streamlit as st
from inference import train_demo, predict_sales, OUTLETS

st.set_page_config(page_title='Big Mart Sales Intelligence', layout='wide')
ROOT = Path(__file__).resolve().parent

@st.cache_data
def load(name):
    return pd.read_csv(ROOT / name)

meta = json.loads((ROOT / 'metadata.json').read_text())
st.title('Big Mart Sales Intelligence')
st.caption('Retail analytics | Regression | Model diagnostics')
page = st.sidebar.radio('Explore', ['Retail Overview', 'Model Performance', 'Error Analysis', 'Explainable AI', 'Business Insights', 'Live Sales Prediction'])
st.sidebar.caption('Research reports and independent fictional regression demo.')

if page == 'Retail Overview':
    a,b,c = st.columns(3)
    a.metric('Labelled records', f"{meta['train_rows']:,}")
    b.metric('Retail outlets', len(load('outlet_summary.csv')))
    c.metric('Unlabelled records', f"{meta['prediction_rows']:,}")
    st.subheader('Average recorded sales by outlet')
    outlets = load('outlet_summary.csv')
    types = st.multiselect('Outlet types', outlets.Outlet_Type.unique().tolist(), default=outlets.Outlet_Type.unique().tolist())
    selected = outlets[outlets.Outlet_Type.isin(types)]
    st.bar_chart(selected.set_index('Outlet_Identifier')['mean_sales'])
    st.dataframe(selected, hide_index=True)
    st.subheader('Product category performance')
    categories = load('category_summary.csv')
    minimum = st.slider('Minimum category observations', 1, int(categories.records.max()), 20)
    categories = categories[categories.records >= minimum]
    st.bar_chart(categories.set_index('Item_Type')['mean_sales'])
    st.dataframe(categories, hide_index=True)
    st.caption('Development sample only. Currency and reporting period are unknown; sample totals are not complete outlet revenue.')
elif page == 'Model Performance':
    e = meta['evaluation']
    a,b,c,d = st.columns(4)
    a.metric('R²', f"{e['R2']:.4f}")
    b.metric('MAE', f"{e['MAE']:,.2f}")
    c.metric('RMSE', f"{e['RMSE']:,.2f}")
    d.metric('RMSE reduction vs baseline', f"{meta['rmse_improvement_percentage']:.2f}%")
    st.subheader('Five-fold cross-validation')
    cv = load('model_comparison.csv')
    metric = st.radio('Metric', ['RMSE','MAE','R2'], horizontal=True)
    st.bar_chart(cv.set_index('Model')[metric])
    st.dataframe(cv, hide_index=True)
    st.subheader('Held-out evaluation (1,705 records)')
    st.dataframe(load('final_evaluation.csv'), hide_index=True)
    st.write('Selected model:', meta['model'])
    st.json(meta['parameters'])
    st.caption('Cross-validation scores are from initial model comparison; held-out scores are from the tuned model. Lower MAE and RMSE are better.')
elif page == 'Error Analysis':
    segment = st.selectbox('Group by', ['Outlet_Type','Item_Type','Outlet_Identifier'])
    errors = load(f'errors_{segment}.csv')
    errors['Relative MAE (%)'] = errors.relative_MAE * 100
    metric = st.radio('Error metric', ['MAE','Relative MAE (%)','bias'], horizontal=True)
    st.bar_chart(errors.set_index(segment)[metric])
    st.dataframe(errors.drop(columns='relative_MAE'), hide_index=True)
    st.caption('Relative MAE is MAE divided by average actual sales, not MAPE. Positive bias means overprediction.')
    st.write('Supermarket Type3 has the highest absolute MAE among outlet types; Grocery Store has the highest relative MAE.')
elif page == 'Explainable AI':
    st.subheader('Permutation feature importance')
    imp = load('feature_importance.csv')
    n = st.slider('Number of features', 3, len(imp), 8)
    st.bar_chart(imp.head(n).set_index('Feature')['MAE_increase'])
    st.dataframe(imp, hide_index=True)
    st.caption('Importance measures the increase in MAE after shuffling a feature. Negative values can occur; importance does not imply causation.')
    st.subheader('Unseen-product stress test')
    st.dataframe(load('unseen_product_stress.csv'), hide_index=True)
    st.write('GroupKFold separates product identifiers across folds. This supplementary development-data test is not an independent new-outlet evaluation.')
elif page == 'Business Insights':
    st.subheader('Business recommendations')
    st.write('Investigate price and outlet characteristics as predictive signals, without assuming causal effects.')
    st.write('Review Grocery Store estimates carefully because relative MAE is high. Compare both absolute and relative errors before prioritising improvements.')
    st.write('Investigate category performance with sample sizes in mind. Collect inventory, promotion and dated sales information before making operational decisions.')
    st.subheader('Limitations')
    st.markdown('''- The original currency and reporting period are unspecified.
- Regression, not time-series forecasting; recorded sales are not necessarily demand.
- Test.csv has no labels, so its prediction accuracy is unknown.
- The notebook clips negative exported predictions to zero; reported evaluation metrics are for unconstrained predictions.
- New-outlet performance is unverified; repeated observations limit statistical inference.
- The live demo uses an independent fictional model, not the original research model.''')
    st.subheader('Exploratory statistical summary')
    st.dataframe(load('statistical_summary.csv'), hide_index=True)

else:
    st.subheader('Live sales prediction — fictional retail data')
    st.warning('Educational simulation only. Not a commercial forecast. Do not enter confidential business data. Hosting infrastructure may log activity.')
    @st.cache_resource
    def demo_model():
        return train_demo()
    model, metrics = demo_model()
    price = st.slider('Fictional listed price (units)', 20.0, 250.0, 100.0)
    visibility = st.slider('Fictional visibility fraction', 0.0, 0.2, 0.1, 0.01)
    outlet = st.selectbox('Fictional outlet type', OUTLETS)
    st.metric('Predicted fictional sales (units)', f'{predict_sales(model, price, visibility, outlet):,.2f}')
    st.caption('Gradient boosting regression trained on generated data. Predictions are clipped to zero. No currency or time period is implied.')
    st.subheader('Independent fictional holdout evaluation')
    st.dataframe(pd.DataFrame({'Metric': list(metrics), 'Value': list(metrics.values())}), hide_index=True)
    st.caption('Synthetic relationships are designed into the generator; these results do not establish real-world accuracy or causal effects.')
