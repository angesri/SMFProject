import streamlit as st
from streamlit_folium import st_folium
import pandas as pd
import folium
import numpy as np
import scipy as sc


# Ladataan mittausdatatt
acc = pd.read_csv("https://raw.githubusercontent.com/angesri/SMFProject/refs/heads/main/Data/Linear%20Acceleration%20Data.csv
")
gps = pd.read_csv("https://raw.githubusercontent.com/angesri/SMFProject/refs/heads/main/Data/Location%20Data.csv")

# Suodatetaan GPS-data
gps = gps[gps['Horizontal Accuracy (m)'] < 4].reset_index(drop=True)

st.markdown(
    "<h1 style='text-align: center;'>Projektin lenkki</h1>",
    unsafe_allow_html=True
)
#Kartan piiro
st.subheader("Karttakuva")

lat1 = gps['Latitude (°)'].mean()
lon1 = gps['Longitude (°)'].mean()

my_map = folium.Map(location=[lat1, lon1], zoom_start=16)

folium.PolyLine(
    gps[['Latitude (°)', 'Longitude (°)']],
    color='blue',
    weight=3.5,
    opacity=1
).add_to(my_map)

st_map = st_folium(my_map, width=900, height=650)




# Haversinen kaava
from math import radians, cos, sin, asin, sqrt
def haversine(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance in kilometers between two points 
    on the earth (specified in decimal degrees)
    """
    #Convert decimal degrees to radians
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    #Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * asin(sqrt(a))
    r = 6371
    return c * r


# Lasketaan kuljettu matka
gps['distance_calc'] = np.zeros(len(gps))

for i in range(len(gps)-1):
    lon_1 = gps['Longitude (°)'][i]
    lon_2 = gps['Longitude (°)'][i+1]
    lat_1 = gps['Latitude (°)'][i]
    lat_2 = gps['Latitude (°)'][i+1]

    gps.loc[i+1, 'distance_calc'] = haversine(lon_1, lat_1, lon_2, lat_2)

# Lasketaan kokonaismatka
gps['total_distance'] = gps['distance_calc'].cumsum()

# Lasketaan keskinopeus
gps_kesto = gps['Time (s)'].iloc[-1] - gps['Time (s)'].iloc[0]
total_distance_km = gps['total_distance'].iloc[-1]
keskinopeus = total_distance_km * 1000 / gps_kesto

# Valitaan y-komponentti, sen kuvaajassa kävelyliike oli selkeimmin havaittavissa
acc = acc.dropna(
    subset=['Time (s)', 'Linear Acceleration y (m/s^2)']
).reset_index(drop=True)

t_acc = acc['Time (s)'].to_numpy()
y_raw = acc['Linear Acceleration y (m/s^2)'].to_numpy()

# Näytteenottoväli ja näytteenottotaajuus
dt_acc = np.median(np.diff(t_acc))
fs = 1 / dt_acc

# Kaistanpäästösuodatus
b, a = sc.signal.butter(
    4,
    [0.5 / (0.5 * fs), 3.5 / (0.5 * fs)],
    btype='band'
)

y_filt = sc.signal.filtfilt(b, a, y_raw)

# Huiput
peaks, _ = sc.signal.find_peaks(
    y_filt,
    distance=int(0.35 * fs),
    prominence=0.6
)

# Askelmäärä suodatetusta datasta
askeleet_suodatus = len(peaks)

#Fourier analyysi
def step_count(df, acc_col='Linear Acceleration y (m/s^2)', time_col='Time (s)'):

    signal = df[acc_col].to_numpy()
    t = df[time_col].to_numpy()
    N = len(signal)
    dt = np.median(np.diff(t))
    fourier = np.fft.rfft(signal - np.mean(signal))
    psd = np.abs(fourier)**2 / N
    freq = np.fft.rfftfreq(N, dt)


    # Rajataan kävelytaajuuksille
    mask = (freq >= 0.7) & (freq <= 3.5)
    freq_pos = freq[mask]
    psd_real = psd[mask]

    #Suurimman tehon taajuus
    f_max = freq_pos[np.argmax(psd_real)]

    #Askelmäärä
    steps = f_max * (t[-1] - t[0])

    return steps, freq_pos, psd_real

#Askelmäärä Fourier-analyysillä
askeleet_fft, freqs, psd = step_count(acc)

#Askelpituus
askelpituus_cm = (total_distance_km * 100000) / askeleet_suodatus

#Tulostetaan tulokset
col1, col2, col3 = st.columns(3)
col1.metric("Askelmäärä suodatuksen kautta", f"{askeleet_suodatus}")
col2.metric("Askelmäärä Fourier analyysillä", f"{askeleet_fft:.0f}")
col3.metric("Kuljettu matka", f"{total_distance_km:.2f} km")
col4, col5 = st.columns(2)
col4.metric("Keskinopeus", f"{keskinopeus:.2f} m/s")
col5.metric("Askelpituus", f"{askelpituus_cm:.0f} cm")


#Suodatetun kiihtyvyysdatan kuvaaja
plot_step = max(1, len(t_acc) // 4000)

acc_chart_df = pd.DataFrame({
    'Aika (s)': (t_acc - t_acc[0])[::plot_step],
    'Suodatettu kiihtyvyys (m/s^2)': y_filt[::plot_step]
})

st.subheader("Suodatettu kiihtyvyysdata Y komponentista")
st.line_chart(
    acc_chart_df,
    x='Aika (s)',
    y='Suodatettu kiihtyvyys (m/s^2)',
    x_label='Aika (s)',
    y_label='Kiihtyvyys (m/s^2)'
)

#Tehospektri kuvaaja
st.subheader("Tehospektri")
psd_chart_df = pd.DataFrame({
    'Taajuus (Hz)': freqs,
    'Teho': psd
})

st.line_chart(
    psd_chart_df,
    x='Taajuus (Hz)',
    y='Teho',
    x_label='Taajuus (Hz)',
    y_label='Teho'
)


