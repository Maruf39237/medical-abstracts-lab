import runpy
from utils.ui import *

st.title('Model Comparison 📊')
st.markdown('#### Explore model rankings and class-wise performance.')
sections = {'Leaderboard': 'leaderboard', 'Class-wise Analysis': 'classwise'}
section = st.segmented_control('Comparison section', list(sections), default='Leaderboard', selection_mode='single', key='results_section', label_visibility='collapsed', width='stretch') or 'Leaderboard'
runpy.run_path(str(ROOT / 'app_pages' / (sections[section] + '.py')), run_name='__main__')
