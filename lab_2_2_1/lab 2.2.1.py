import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator

l_s = 900
sigma_l_s = 0.1 * 100
V = 420/10**6
sigma_V = 10/10**6

data_1 = pd.read_csv('1.csv')
data_2 = pd.read_csv('2.csv')
data_3 = pd.read_csv('3.csv')
data_4 = pd.read_csv('4.csv')
data_5 = pd.read_csv('5.csv')

time_1 = data_1['t (s)']
voltage_1 = data_1['V (mV)']
time_2 = data_2['t (s)']
voltage_2 = data_2['V (mV)']
time_3 = data_3['t (s)']
voltage_3 = data_3['V (mV)']
time_4 = data_4['t (s)']
voltage_4 = data_4['V (mV)']
time_5 = data_5['t (s)']
voltage_5 = data_5['V (mV)']

ln_voltage_1 = np.log(voltage_1)
ln_voltage_2 = np.log(voltage_2)
ln_voltage_3 = np.log(voltage_3)
ln_voltage_4 = np.log(voltage_4)
ln_voltage_5 = np.log(voltage_5)

errors_voltage_1 = 0.0035 * voltage_1 + 0.0005 * 100
errors_voltage_2 = 0.0035 * voltage_2 + 0.0005 * 100
errors_voltage_3 = 0.0035 * voltage_3 + 0.0005 * 100
errors_voltage_4 = 0.0035 * voltage_4 + 0.0005 * 100
errors_voltage_5 = 0.0035 * voltage_5 + 0.0005 * 100

ln_errors_voltage_1 = errors_voltage_1/voltage_1*errors_voltage_1
ln_errors_voltage_2 = errors_voltage_2/voltage_2*errors_voltage_2
ln_errors_voltage_3 = errors_voltage_3/voltage_1*errors_voltage_3
ln_errors_voltage_4 = errors_voltage_4/voltage_4*errors_voltage_4
ln_errors_voltage_5 = errors_voltage_5/voltage_5*errors_voltage_5


def mnk(x, y):
    k_m = (np.mean(x*y) - np.mean(x)*np.mean(y))/(np.mean(x**2)-np.mean(x)**2)
    b_m = np.mean(y) - k_m*np.mean(x)
    return k_m, b_m

def sigma_k(x, y):
    k, b = mnk(x, y)
    n = len(x)
    sigma = np.sqrt((np.mean(y**2) - np.mean(y)**2)/(np.mean(x**2) - np.mean(x)**2) - k**2)/np.sqrt(n)
    return sigma

def sigma_b(x, y):
    return sigma_k(x, y) * np.sqrt(np.mean(x**2))

def sigma_d(d, tau, sigma_tau):
    sigma = np.sqrt((sigma_V**2 * l_s**2 / 4 / tau**2) + (sigma_l_s**2 * V**2 / 4 / tau**2) + (sigma_tau**2 * V**2 * l_s ** 2 / 4 / tau ** 4))
    eps = sigma / d * 100
    return sigma, eps

def sigma_s(s, path, n, sigma_n, sigma_path):
    sigma = np.sqrt(sigma_n**2 / n**4 / path**2 + sigma_path**2 / n ** 2 / path ** 2)
    eps = sigma / s * 100
    return sigma, eps
'''Блок 1 - нахождение коэффициента диффузии'''

k_1, b_1 = mnk(time_1, ln_voltage_1)
k_2, b_2 = mnk(time_2, ln_voltage_2)
k_3, b_3 = mnk(time_3, ln_voltage_3)
k_4, b_4 = mnk(time_4, ln_voltage_4)
k_5, b_5 = mnk(time_5, ln_voltage_5)

sigma_k_1 = sigma_k(time_1, ln_voltage_1)
sigma_k_2 = sigma_k(time_2, ln_voltage_2)
sigma_k_3 = sigma_k(time_3, ln_voltage_3)
sigma_k_4 = sigma_k(time_4, ln_voltage_4)
sigma_k_5 = sigma_k(time_5, ln_voltage_5)

tau_1 = -1/k_1
tau_2 = -1/k_2
tau_3 = -1/k_3
tau_4 = -1/k_4
tau_5 = -1/k_5

sigma_tau_1 = sigma_k_1/k_1**2
sigma_tau_2 = sigma_k_2/k_2**2
sigma_tau_3 = sigma_k_3/k_3**2
sigma_tau_4 = sigma_k_4/k_4**2
sigma_tau_5 = sigma_k_5/k_5**2

eps_tau_1 = sigma_tau_1 / tau_1 * 100
eps_tau_2 = sigma_tau_2 / tau_2 * 100
eps_tau_3 = sigma_tau_3 / tau_3 * 100
eps_tau_4 = sigma_tau_4 / tau_4 * 100
eps_tau_5 = sigma_tau_5 / tau_5 * 100

D1 = V * l_s / 2 / tau_1
D2 = V * l_s / 2 / tau_2
D3 = V * l_s / 2 / tau_3
D4 = V * l_s / 2 / tau_4
D5 = V * l_s / 2 / tau_5

sigma_D1, eps_D1 = sigma_d(D1, tau_1, sigma_tau_1)
sigma_D2, eps_D2 = sigma_d(D2, tau_2, sigma_tau_2)
sigma_D3, eps_D3 = sigma_d(D3, tau_3, sigma_tau_3)
sigma_D4, eps_D4 = sigma_d(D4, tau_4, sigma_tau_4)
sigma_D5, eps_D5 = sigma_d(D5, tau_5, sigma_tau_5)

'''Блок 2 - установление зависимости коэффициента диффузии от давления'''

pressure = np.array([44.8, 63.4, 82, 93.3, 119])
sigma_pressure = np.array([1.865 for i in range(5)])
sigma_rec_pressure = np.array([sigma_pressure[i] / pressure[i] ** 2 for i in range(5)])

'''Рассматриваем все точки'''

rec_pressure_1 = 1 / pressure
D_1 = np.array([D1, D2, D3, D4, D5])
sigma_D = np.array([sigma_D1, sigma_D2, sigma_D3, sigma_D4, sigma_D5])

k_d_1, b_d_1 = mnk(rec_pressure_1, D_1)
sigma_k_d_1 = sigma_k(rec_pressure_1, D_1)
sigma_b_d_1 = sigma_b(rec_pressure_1, D_1)

D_atm_1 = k_d_1 * (1 / 760) + b_d_1
sigma_D_atm_1 = np.sqrt(sigma_k_d_1 ** 2 * 1 / 760 ** 2 + sigma_b_d_1 ** 2)
eps_D_atm_1 = sigma_D_atm_1 / D_atm_1 * 100

'''Выкидываем первую'''

rec_pressure_2 = rec_pressure_1[1:]
D_2 = D_1[1:]
k_d_2, b_d_2 = mnk(rec_pressure_2, D_2)
sigma_k_d_2 = sigma_k(rec_pressure_2, D_2)
sigma_b_d_2 = sigma_b(rec_pressure_2, D_2)

D_atm_2 = k_d_2 * (1 / 760) + b_d_2
sigma_D_atm_2 = np.sqrt(sigma_k_d_2 ** 2 * 1 / 760 ** 2 + sigma_b_d_2 ** 2)
eps_D_atm_2 = sigma_D_atm_1 / D_atm_2 * 100

'''Блок 3 - оценка длины свободного пробега и сечения столкновений атомов гелия с молекулами воздуха'''

v = np.sqrt(8 * 8.31 * 295 / 0.004 / np.pi)

path_1 = 3 * D1 / v
path_2 = 3 * D2 / v
path_3 = 3 * D3 / v
path_4 = 3 * D4 / v
path_5 = 3 * D5 / v
path_atm = 3 * D_atm_2 / v

sigma_path_1 = 3 / v * sigma_D1
sigma_path_2 = 3 / v * sigma_D2
sigma_path_3 = 3 / v * sigma_D3
sigma_path_4 = 3 / v * sigma_D4
sigma_path_5 = 3 / v * sigma_D5
sigma_path_atm = 3 / v * sigma_D_atm_2

eps_path_1 = sigma_path_1 / path_1 * 100
eps_path_2 = sigma_path_2 / path_2 * 100
eps_path_3 = sigma_path_3 / path_3 * 100
eps_path_4 = sigma_path_4 / path_4 * 100
eps_path_5 = sigma_path_5 / path_5 * 100
eps_path_atm = sigma_path_atm / path_atm * 100

n_1 = 133.3 * pressure[0] / 295 / 1.38 / 10 ** (-23)
n_2 = 133.3 * pressure[1] / 295 / 1.38 / 10 ** (-23)
n_3 = 133.3 * pressure[2] / 295 / 1.38 / 10 ** (-23)
n_4 = 133.3 * pressure[3] / 295 / 1.38 / 10 ** (-23)
n_5 = 133.3 * pressure[4] / 295 / 1.38 / 10 ** (-23)
n_atm = 133.3 * 760 / 295 / 1.38 / 10 ** (-23)

s_1 = 1 / n_1 / path_1
s_2 = 1 / n_1 / path_1
s_3 = 1 / n_1 / path_1
s_4 = 1 / n_1 / path_1
s_5 = 1 / n_1 / path_1
s_atm = 1 / n_1 / path_1

sigma_n = 133.3 * 1.865 / 295 / 1.38 / 10 ** (-23)

eps_n_1 = sigma_n / n_1 * 100
eps_n_2 = sigma_n / n_2 * 100
eps_n_3 = sigma_n / n_3 * 100
eps_n_4 = sigma_n / n_4 * 100
eps_n_5 = sigma_n / n_5 * 100
eps_n_6 = sigma_n / n_atm * 100

sigma_s_1, eps_s_1 = sigma_s(s_1, path_1, n_1, sigma_n, sigma_path_1)
sigma_s_2, eps_s_2 = sigma_s(s_2, path_2, n_2, sigma_n, sigma_path_2)
sigma_s_3, eps_s_3 = sigma_s(s_3, path_3, n_3, sigma_n, sigma_path_3)
sigma_s_4, eps_s_4 = sigma_s(s_4, path_4, n_4, sigma_n, sigma_path_4)
sigma_s_5, eps_s_5 = sigma_s(s_5, path_5, n_5, sigma_n, sigma_path_5)
sigma_s_atm, eps_s_atm = sigma_s(s_atm, path_atm, n_atm, sigma_n, sigma_path_atm)

'''Блок 4 - графики'''

'''График 1'''
plt.figure()
plt.title('Кривые зависимости напряжения от времени', fontsize=15)
plt.errorbar(time_1, voltage_1, yerr=errors_voltage_1, fmt='.', color='blue', ecolor='blue', label='1: 45 торр')
plt.errorbar(time_2, voltage_2, yerr=errors_voltage_2, fmt='.', color='red', ecolor='red', label='2: 63.5 торр')
plt.errorbar(time_3, voltage_3, yerr=errors_voltage_3, fmt='.', color='green', ecolor='green', label='3: 82 торр')
plt.errorbar(time_4, voltage_4, yerr=errors_voltage_4, fmt='.', color='orange', ecolor='orange', label='4: 93 торр')
plt.errorbar(time_5, voltage_5, yerr=errors_voltage_5, fmt='.', color='purple', ecolor='purple', label='5: 119 торр')

plt.text(time_1.iloc[-1], voltage_1.iloc[-1], ' 1', fontsize=12, fontweight='bold', va='center', color='blue')
plt.text(time_2.iloc[-1], voltage_2.iloc[-1], ' 2', fontsize=12, fontweight='bold', va='center', color='red')
plt.text(time_3.iloc[-1], voltage_3.iloc[-1], ' 3', fontsize=12, fontweight='bold', va='center', color='green')
plt.text(time_4.iloc[-1], voltage_4.iloc[-1], ' 4', fontsize=12, fontweight='bold', va='center', color='orange')
plt.text(time_5.iloc[-1], voltage_5.iloc[-1], ' 5', fontsize=12, fontweight='bold', va='center', color='purple')

plt.legend(loc='best', fontsize=13, title='Экспериментальные кривые зависимости \nнапряжения на мосте от времени',
           title_fontsize=14, framealpha=0.9)

ax = plt.gca()
ax.xaxis.set_major_locator(MultipleLocator(50))
ax.yaxis.set_major_locator(MultipleLocator(2))
ax.xaxis.set_minor_locator(MultipleLocator(25))
ax.yaxis.set_minor_locator(MultipleLocator(1))

plt.grid(True, which='major', linestyle='-', linewidth=0.8, color='gray', alpha=0.7)
plt.grid(True, which='minor', linestyle='-', linewidth=0.4, color='gray', alpha=0.7)

plt.xlabel('Время, с', fontsize=14)
plt.ylabel('Напряжение, мВ', fontsize=14)

'''График 2'''
plt.title('Кривые зависимости напряжения от времени в логарифмическом масштабе', fontsize=15)
plt.figure()
plt.errorbar(time_1, ln_voltage_1, yerr=ln_errors_voltage_1, fmt='.', color='blue', ecolor='blue', label='1: 45 торр')
plt.errorbar(time_2, ln_voltage_2, yerr=ln_errors_voltage_2, fmt='.', color='red', ecolor='red', label='2: 63.5 торр')
plt.errorbar(time_3, ln_voltage_3, yerr=ln_errors_voltage_3, fmt='.', color='green', ecolor='green', label='3: 82 торр')
plt.errorbar(time_4, ln_voltage_4, yerr=ln_errors_voltage_4, fmt='.', color='orange', ecolor='orange', label='4: 93 торр')
plt.errorbar(time_5, ln_voltage_5, yerr=ln_errors_voltage_5, fmt='.', color='purple', ecolor='purple', label='5: 119 торр')

t1 = np.arange(0, 200, 10)
t2 = np.arange(0, 250, 10)
t3 = np.arange(0, 350, 10)

plt.plot(t1, k_1*t1 + b_1, color='blue')
plt.plot(t2, k_2*t2 + b_2, color='red')
plt.plot(t2, k_3*t2 + b_3, color='green')
plt.plot(t3, k_4*t3 + b_4, color='orange')
plt.plot(t3, k_5*t3 + b_5, color='purple')

plt.text(time_1.iloc[-1], ln_voltage_1.iloc[-1], ' 1', fontsize=12, fontweight='bold', va='center', color='blue')
plt.text(time_2.iloc[-1], ln_voltage_2.iloc[-1], ' 2', fontsize=12, fontweight='bold', va='center', color='red')
plt.text(time_3.iloc[-1], ln_voltage_3.iloc[-1], ' 3', fontsize=12, fontweight='bold', va='center', color='green')
plt.text(time_4.iloc[-1], ln_voltage_4.iloc[-1], ' 4', fontsize=12, fontweight='bold', va='center', color='orange')
plt.text(time_5.iloc[-1], ln_voltage_5.iloc[-1], ' 5', fontsize=12, fontweight='bold', va='center', color='purple')

plt.legend(loc='best', fontsize=13, title='Экспериментальные кривые зависимости напряжения на мосте от времени'
                                           '\nв логарифмическом масштабе по оси ординат',
           title_fontsize=14, framealpha=0.9)

ax = plt.gca()
ax.xaxis.set_major_locator(MultipleLocator(50))
ax.yaxis.set_major_locator(MultipleLocator(0.2))
ax.xaxis.set_minor_locator(MultipleLocator(25))
ax.yaxis.set_minor_locator(MultipleLocator(0.1))

plt.grid(True, which='major', linestyle='-', linewidth=0.8, color='gray', alpha=0.7)
plt.grid(True, which='minor', linestyle='-', linewidth=0.4, color='gray', alpha=0.7)

plt.xlabel('Время, с', fontsize=14)
plt.ylabel('Напряжение, ln(мВ)', fontsize=14)

'''График 3'''
plt.figure()
p = np.arange(0.001, 0.030, 0.001)
plt.errorbar(rec_pressure_1, D_1*10000, xerr=sigma_rec_pressure, yerr=sigma_D*10000, fmt='.', color='black')
plt.plot(p, (k_d_1*p + b_d_1)*10**4, label='Аппроксимация по всем точкам', color='blue')
plt.plot(p, (k_d_2*p + b_d_2)*10**4, color='red', label='Аппроксимация без учета точки,\n'
                                   'соответствующей давлению 45 торр')

plt.xlabel(r'Обратное давление, $\frac{1}{торр}$', fontsize=14)
plt.ylabel(r'Коэффициент диффузии D, $\frac{м^2}{c} \cdot 10^{-4}$', fontsize=14)

ax = plt.gca()
ax.xaxis.set_major_locator(MultipleLocator(0.005))
ax.yaxis.set_major_locator(MultipleLocator(2))
ax.xaxis.set_minor_locator(MultipleLocator(0.0025))
ax.yaxis.set_minor_locator(MultipleLocator(1))

plt.grid(True, which='major', linestyle='-', linewidth=0.8, color='gray', alpha=0.7)
plt.grid(True, which='minor', linestyle='-', linewidth=0.4, color='gray', alpha=0.7)

plt.legend(fontsize=13, title_fontsize=14, framealpha=0.9)
plt.title('Зависимость коэффицента диффузии от давления', fontsize=15)
plt.show()