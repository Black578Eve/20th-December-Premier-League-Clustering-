import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans

st.title(" 🥅Premier League Sunday Clustering 🥅")
st.write("20 December 2026: Brighton 4-0 Ipswich, Nottingham Forest 2-1 Everton, Sunderland 2-2 Crystal Palace, Arsenal 3-2 Manchester United")

data = {
    'Team': ['Brighton','Ipswich','Nottm Forest','Everton',
             'Sunderland','Crystal Palace','Arsenal','Man United'],
    'Goals_For': [4,0,2,1,2,2,3,2],
    'Goals_Against': [0,4,1,2,2,2,2,3],
    'Points': [3,0,3,0,1,1,3,0]
}
df = pd.DataFrame(data)

X = df[['Goals_For','Goals_Against','Points']]

model = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(X).astype(str)
df['Size'] = df['Points'] + 1

st.dataframe(df)

fig = px.scatter(
    df,
    x='Goals_For',
    y='Goals_Against',
    color='Cluster',
    text='Team',
    size='Size',
    title='Football Clustering: Sunday 20 Dec Teams'
)
fig.update_traces(textposition='top center')
st.plotly_chart(fig)

st.success("Clustering groups teams with similar goals scored, goals conceded, and points.")