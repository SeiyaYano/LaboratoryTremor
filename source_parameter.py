target_experiment = "0p_atg"

import h5py
import numpy as np
from scipy.signal import windows,butter,sosfiltfilt
from scipy.interpolate import interp1d
from scipy.special import beta
from scipy.optimize import curve_fit
from scipy.ndimage import uniform_filter1d
import pandas as pd

sampling_rate = 50 * 1e6 # Hz
frequency_band = [5e5,1e7] # Hz
distance = 44.0 * 1e-3 # m
height = 8.0*1e-3 # m
amp_sens_mean = 2567.6244 # Sawa et al. (2025)
wave_type = "S"
SN_threshold = 2.0
SN_valid_fraction = 0.5
source_model = "Brune" # "Boatwright"
ignore_freq_band = None

apparatus_info_dict = {
    "thickness":{
        "SiC":2.0 * 1e-3, # 2.0 mm
        "Alumina":18.0 * 1e-3, # 18.0 mm
        "WC":20.0 * 1e-3 # 20.0 mm
    },
    "vp":{
        "SiC":10.0 * 1e3, # 10.0 km/s
        "Alumina":11.0 * 1e3, # 11.0 km/s
        "WC":6.4 * 1e3 # 6.4 km/s
    },
    "vs":{
        "SiC":10.0 * 1e3 / np.sqrt(3.0), # 10.0/√3 km/s
        "Alumina":11.0 * 1e3 / np.sqrt(3.0), # 11.0/√3 km/s
        "WC":6.4 * 1e3 / np.sqrt(3.0) # 6.4/√3 km/s
    },
    "density":{
        "SiC":3.0 * 1e3, # 3.0 *1e3 kg/m3
        "Alumina":3.8 * 1e3, # 3.8 *1e3 kg/m3
        "WC":15.0 * 1e3 # 15.0 *1e3 kg/m3
    }
}

def single_taper(y,taper_type,alpha=0.01):
    if taper_type == "tukey":
        taper = windows.tukey(len(y),alpha=alpha)
    
    return taper

def calculate_detrended_cumulative_value(time,cumulative_value,detrend_time_range):
    detrend_start,detrend_end = detrend_time_range
    idx_detrend = np.where((detrend_start<=time)&(time<=detrend_end))[0]
    coef = np.polyfit(time[idx_detrend],cumulative_value[idx_detrend],1)
    a,b = coef
    fitted_line = a*time
    
    detrended_cumulative_value = cumulative_value - fitted_line
    detrended_cumulative_value -= detrended_cumulative_value[0]
    scaled_detrended_cumulative_value = detrended_cumulative_value / detrended_cumulative_value[-1]
    
    return {
        "detrended cumulative value":detrended_cumulative_value,
        "scaled detrended cumulative value":scaled_detrended_cumulative_value
    }

def calculate_minimum_energy_duration(t,y,sampling_rate,portion,detrend_time_range):
    if portion > 0.5:
        raise ValueError(f"portion ({portion}) should be <= 0.5")
    
    dt = 1.0 / sampling_rate
    cumulative_energy = np.cumsum(y**2)*dt
    cumulative_energy -= cumulative_energy[0]

    if cumulative_energy[-1] == 0:
        return None
    
    if detrend_time_range is not None:
        res = calculate_detrended_cumulative_value(t,cumulative_energy,detrend_time_range)
        cumulative_energy = res["detrended cumulative value"]
        scaled_cumulative_energy = res["scaled detrended cumulative value"]
    else:
        scaled_cumulative_energy = cumulative_energy / cumulative_energy[-1]
    
    interp_func = interp1d(scaled_cumulative_energy,t,bounds_error=False,fill_value="extrapolate")
    energy_percentage_list = np.array([5,10,20,25,30,40,50,60,70,75,80,90,95])
    energy_fraction_list = energy_percentage_list / 100.0
    energy_time_list = interp_func(energy_fraction_list)

    energy_arrival_time_dict = {f"{p}%":ti for p,ti in zip(energy_percentage_list,energy_time_list)}

    # minimum energy duration
    p1 = np.arange(501) / 1000.0
    p2 = p1 + portion

    t1 = interp_func(p1)
    t2 = interp_func(p2)

    duration_array = t2 - t1

    idx = np.argmin(duration_array)

    duration = duration_array[idx]
    ts = t1[idx]
    te = t2[idx]

    if duration <= 0:
        return None

    mask = (ts <= t) & (t <= te)
    if np.sum(mask) == 0:
        return None
    
    seismic_energy = cumulative_energy[mask][-1] - cumulative_energy[mask][0]

    return {
        "t":t,
        "y":y,
        "cumulative energy":cumulative_energy,
        "scaled cumulative energy":scaled_cumulative_energy,
        "interval":[ts,te],
        "duration":duration,
        "seismic energy":seismic_energy,
        "energy arrival time dict":energy_arrival_time_dict
    }

def calculate_effective_value(path_length_sample,vp_sample,vs_sample,density_sample):
    thickness_list = np.array([path_length_sample] + [apparatus_info_dict["thickness"][key] for key in apparatus_info_dict["thickness"].keys()])
    vp_list = np.array([vp_sample] + [apparatus_info_dict["vp"][key] for key in apparatus_info_dict["vp"].keys()])
    vs_list = np.array([vs_sample] + [apparatus_info_dict["vs"][key] for key in apparatus_info_dict["vs"].keys()])
    density_list = np.array([density_sample] + [apparatus_info_dict["density"][key] for key in apparatus_info_dict["density"].keys()])

    effective_vp = np.sum(thickness_list) / np.sum(thickness_list / vp_list)
    effective_vs = np.sum(thickness_list) / np.sum(thickness_list / vs_list)
    effective_density = np.sum(thickness_list * density_list) / np.sum(thickness_list)

    return {
        "vp":effective_vp, # m/s
        "vs":effective_vs, # m/s
        "density":effective_density # kg/m3
    }

def calculate_time_domain_seismic_energy(t,wav,distance,density,velocity,wav_type="velocity",spreading="sphere",radius=None,detrend_time_range=None,sampling_rate=None):
    if wav_type == "displacement":
        v = np.gradient(wav,t)
    if wav_type == "velocity":
        v = wav

    if detrend_time_range is None:
        if spreading == "cylinder":
            ene = 2 * np.pi * radius**2 * density * velocity * np.trapz(v**2,t)
        if spreading == "sphere":
            ene = 4 * np.pi * distance**2 * density * velocity * np.trapz(v**2,t)
    else:
        if sampling_rate is None:
            sampling_rate = 1.0 / np.mean(t[1:] - t[:-1])
        res = calculate_minimum_energy_duration(t,v,sampling_rate,0.1,detrend_time_range)
        if res is None:
            return None
        if spreading == "cylinder":
            ene = 2 * np.pi * radius**2 * density * velocity * res["cumulative energy"][-1]
        if spreading == "sphere":
            ene = 4 * np.pi * distance**2 * density * velocity * res["cumulative energy"][-1]

    return ene

def interpolate_spectrum(freq,spec,freq_target,log=True,extrapolate_mode="gradient"):
    freq = np.array(freq,dtype=float)
    spec = np.array(spec,dtype=float)
    freq_target = np.array(freq_target,dtype=float)
    
    # sort
    sort_idx = np.argsort(freq)
    freq = freq[sort_idx]
    spec = spec[sort_idx]

    if log:
        xlist = np.log(freq)
        ylist = np.log(spec)
        flist = np.log(freq_target)
    else:
        xlist = freq
        ylist = spec
        flist = freq_target
    
    if extrapolate_mode == "constant":
        interpolator = interp1d(
            xlist,ylist, 
            kind = "linear", 
            bounds_error = False, 
            fill_value = (ylist[0],ylist[-1])
        )
    elif extrapolate_mode == "gradient":
        interpolator = interp1d(
            xlist,ylist,
            kind = "linear", 
            bounds_error = False,
            fill_value = "extrapolate"
        )

    vlist = interpolator(flist)

    if log:
        vlist = np.exp(vlist)
    else:
        vlist = vlist

    if np.isscalar(freq_target):
        return float(vlist)
        
    return vlist

class SourceSpectralFitting():
    def __init__(self,freq_band,sn_threshold,wave_type,geometric_spreading_model,source_model,ignore_freq_band=None):
        self.freq_band = freq_band
        self.ignore_freq_band = ignore_freq_band
        self.sn_threshold = sn_threshold
        self.wave_type = wave_type
        self.geometric_spreading_model = geometric_spreading_model
        self.source_model = source_model

    def std_ln_Dobsijf(self,sn_spec,ratio_mode="amplitude"):
        if ratio_mode == "amplitude":
            std_ln_D_obs = np.sqrt(2.0/np.pi) / np.maximum(np.abs(sn_spec),1.0)
        return std_ln_D_obs
    
    def velocity_to_density(self,v,wave_type): # m/s -> kg/m3 (Brocher, 2005)
        if v < 100.0:
            raise ValueError("Velocity should be in [m/s]")

        if wave_type == "P":
            vp = v / 1000.0 # km/s
            rho = 1.6612*vp - 0.4721*vp**2 + 0.0671*vp**3 - 0.0043*vp**4 + 0.000106*vp**5 # g/cm3
        if wave_type == "S":
            vs = v / 1000.0 # km/s
            vp = 0.9409 + 2.0947*vs - 0.8206*vs**2 + 0.2683*vs**3 - 0.0251*vs**4 # km/s
            rho = 1.6612*vp - 0.4721*vp**2 + 0.0671*vp**3 - 0.0043*vp**4 + 0.000106*vp**5 # g/cm3

        rho *= 10**3 # kg/m3

        return rho

    def calculate_corner_frequency(self,seismic_moment,stress_drop,source_velocity):
        if source_velocity < 100.0:
            raise ValueError("Velocity should be in [m/s]")
        
        if self.wave_type == "S":
            fc = 0.21 * source_velocity * (16*stress_drop/(7*seismic_moment))**(1/3) # Madariaga, 1976
        
        return fc

    def calculate_stress_drop(self,seismic_moment,corner_frequency,source_velocity):
        if source_velocity < 100.0:
            raise ValueError("Velocity should be in [m/s]")

        stress_drop = (corner_frequency / (0.21*source_velocity))**3 * 7*seismic_moment / 16

        return stress_drop

    def calculate_seismic_energy(self,seismic_moment,corner_frequency,source_velocity,source_density,wave_type):
        if self.source_model == "Brune":
            gamma,n = 1.0,2.0
        elif self.source_model == "Boatwright":
            gamma,n = 2.0,2.0

        a = gamma * n
        b = 1.0 / gamma
    
        if wave_type == "P":
            coefficient = 8 * np.pi**2 * seismic_moment**2 * corner_frequency**3 / (15 * np.pi * source_density * source_velocity**5)
        if wave_type == "S":
            coefficient = 8 * np.pi**2 * seismic_moment**2 * corner_frequency**3 / (10 * np.pi * source_density * source_velocity**5)
        seismic_energy = coefficient * beta(3/a,(2*a*b-3)/a) / a

        return seismic_energy

    def Dif(self,freq,seismic_moment,corner_frequency):
        if self.source_model == "Brune":
            gamma,n = 1.0,2.0
        elif self.source_model == "Boatwright":
            gamma,n = 2.0,2.0
        
        D_term = seismic_moment / (1 + (freq/corner_frequency)**(gamma*n)) ** (1/gamma)

        return D_term

    def std_ln_Dif(self,freq,seismic_moment,std_ln_seismic_moment,corner_frequency,std_ln_corner_frequency):
        if self.source_model == "Brune":
            factor = (freq / corner_frequency)**2 / (1 + (freq / corner_frequency)**2)
            var = std_ln_seismic_moment**2 + 4 * factor**2 * std_ln_corner_frequency**2

        elif self.source_model == "Boatwright":
            factor = (freq / corner_frequency)**4 / (1 + (freq / corner_frequency)**4)
            var = std_ln_seismic_moment**2 + 4 * factor**2 * std_ln_corner_frequency**2

        std = np.sqrt(var)

        return std

    def Rijf(self,mode,term="far",theta=None,phi=None):
        if term == "far":
            if self.wave_type == "P":
                if theta is not None and phi is not None:
                    R = np.abs(np.sin(2*theta) * np.cos(phi))
                else:
                    if mode == "amplitude":
                        pass
                    elif mode == "RMS":
                        R = np.sqrt(4.0 / 15.0)
                    elif mode == "ln amplitude":
                        pass
            elif self.wave_type == "S":
                if theta is not None and phi is not None:
                    R = np.sqrt(np.abs((np.cos(2*theta) * np.cos(phi))**2 + (np.cos(theta) * np.sin(phi))**2))
                else:
                    if mode == "amplitude":
                        pass
                    elif mode == "RMS":
                        R = np.sqrt(2.0 / 5.0)
                    elif mode == "ln amplitude":
                        R = np.exp(2 * np.log(2) - 2)
        
        return R

    def std_ln_Rij(self,term="far"):
        if term == "far":
            if self.wave_type == "P":
                pass
            elif self.wave_type == "S":
                std_ln_R_term = np.sqrt(0.230)
        
        return std_ln_R_term

    def Gij(self,distance,source_velocity,source_density,receiver_velocity=None,receiver_density=None):
        if source_velocity < 100.0:
            raise ValueError("Velocity should be in [m/s]")
        if source_density < 100.0:
            raise ValueError("Density should be in [kg/m3]")

        if receiver_velocity is not None and receiver_velocity < 100.0:
            raise ValueError("Velocity should be in [m/s]")
        if receiver_density is not None and receiver_density < 100.0:
            raise ValueError("Density should be in [kg/m3]")

        if self.geometric_spreading_model == "isotropic":
            receiver_velocity = source_velocity
            receiver_density = source_density
        elif self.geometric_spreading_model == "layered":
            if receiver_velocity is None or receiver_density is None:
                raise ValueError("Need receiver velocity and density")

        inv_factor = 4 * np.pi * np.sqrt(source_density*receiver_density*source_velocity*receiver_velocity) * source_velocity**2 * distance
        G_term = 1.0 / inv_factor

        return G_term

    def std_ln_Gij(self,distance,source_velocity,std_source_velocity,source_density,std_source_density,
                   x,x_std,y,y_std,z,z_std,
                   receiver_velocity=None,std_receiver_velocity=None,receiver_density=None,std_receiver_density=None):

        if self.geometric_spreading_model == "isotropic":
            var1 = (std_source_density / source_density) ** 2
            var2 = 9 * (std_source_velocity / source_velocity) ** 2
            var3 = (x**2*x_std**2 + y**2*y_std**2 + z**2*z_std**2) / (x**2 + y**2 + z**2) ** 2
            var = var1 + var2 + var3
        elif self.geometric_spreading_model == "layered":
            var1 = 1/4 * (std_source_density / source_density) ** 2
            var2 = 1/4 * (std_receiver_density / receiver_density) ** 2
            var3 = 25/4 * (std_source_velocity / source_velocity) ** 2
            var4 = 1/4 * (std_receiver_velocity / receiver_velocity) ** 2
            var5 = (x**2*x_std**2 + y**2*y_std**2 + z**2*z_std**2) / (x**2 + y**2 + z**2) ** 2
            var = var1 + var2 + var3 + var4 + var5
        
        std_ln_G_term = np.sqrt(var)

        return std_ln_G_term

    def Pijf(self,freq,raypath_segment_dict):
        ln_Pijf = np.zeros_like(freq)
        for k in raypath_segment_dict.keys():
            dl = raypath_segment_dict[k]["length"]
            v = raypath_segment_dict[k]["velocity at center"]

            if v < 100.0:
                raise ValueError("Velocity should be in [m/s]")

            if "Q" in raypath_segment_dict[k].keys():
                if np.isscalar(raypath_segment_dict[k]["Q"]):
                    Q = raypath_segment_dict[k]["Q"]
                else:
                    Q = interpolate_spectrum(
                        raypath_segment_dict[k]["frequency"],
                        raypath_segment_dict[k]["Q"],
                        freq,
                        log = True,
                        extrapolate_mode = "gradient"
                    )
                t_star = dl / (v * Q)
            elif "t star" in raypath_segment_dict[k].keys():
                if np.isscalar(raypath_segment_dict[k]["t star"]):
                    t_star = raypath_segment_dict[k]["t star"]
                else:
                    t_star = interpolate_spectrum(
                        raypath_segment_dict[k]["frequency"],
                        raypath_segment_dict[k]["t star"],
                        freq,
                        log = True,
                        extrapolate_mode = "gradient"
                    )
            
            ln_Pijf += -np.pi * freq * t_star
        
        Pijf = np.exp(ln_Pijf)
        return Pijf

    def std_ln_Pijf(self,freq,raypath_segment_dict,raypath_segment_std_dict,x,x_std,y,y_std,z,z_std):
        if len(raypath_segment_dict.keys()) == 1:
            k = list(raypath_segment_dict.keys())[0]
            if "Q" in raypath_segment_dict[k].keys() and "ln Q std" in raypath_segment_std_dict[k].keys():
                v = raypath_segment_dict[k]["velocity at center"]

                if v < 100.0:
                    raise ValueError("Velocity should be in [m/s]")

                factor = 2 * np.pi * freq / (2 * raypath_segment_dict[k]["Q"] * v)
                var1 = (x**2*x_std**2 + y**2*y_std**2 + z**2*z_std**2) / (x**2 + y**2 + z**2)
                var2 = (x**2 + y**2 + z**2) * raypath_segment_std_dict[k]["ln Q std"]**2
                var3 = (x**2 + y**2 + z**2) / v**2 * raypath_segment_std_dict[k]["velocity at center std"]**2
                var = (var1 + var2 + var3) * factor**2
            
            elif "t star" in  raypath_segment_dict[k].keys() and "ln t star std" in raypath_segment_std_dict[k].keys():
                var = (np.pi * freq * raypath_segment_dict[k]["t star"])**2 * raypath_segment_std_dict[k]["ln t star std"]**2
        
        std_ln_P_term = np.sqrt(var)
        
        return std_ln_P_term

    def std_ln_Sjf(self,freq,raw_spec,smoothed_spec):
        var = (np.log(raw_spec) - np.log(smoothed_spec))**2
        std_ln_S_term = np.sqrt(var)

        return std_ln_S_term

    def fitting_single_event_single_spectrum_for_seismic_moment_and_t_star(self,freq,obs_spec,sn_spec,corner_frequency,init_dict,R_info_dict,G_info_dict,raypath_segment_dict,S_info_dict,sigma_ln_spec=None):
        # effective frequency band
        mask = (self.freq_band[0] <= freq) & (freq <= self.freq_band[1]) & (sn_spec >= self.sn_threshold)
        if self.ignore_freq_band is not None:
            mask_ignore = (self.ignore_freq_band[0]<=freq) & (freq<=self.ignore_freq_band[1])
            mask &= ~mask_ignore

        # correction
        R_term = self.Rijf(
            R_info_dict["mode"],
            R_info_dict["term"],
            R_info_dict["theta"],
            R_info_dict["phi"]
        )
        G_term = self.Gij(
            G_info_dict["distance"],
            G_info_dict["source velocity"],
            G_info_dict["source density"],
            receiver_velocity = G_info_dict["receiver velocity"],
            receiver_density = G_info_dict["receiver density"]
            )
        S_term = S_info_dict["spectrum"] if S_info_dict is not None else 1.0
        
        corrected_obs_spec = np.exp(np.log(obs_spec) - np.log(R_term) - np.log(G_term) - np.log(S_term))

        # initial
        if init_dict["seismic moment"] is None:
            init_dict["seismic moment"] = np.exp(np.median(np.log(corrected_obs_spec)[mask][:5]))
        if init_dict["t star"] is None:
            init_dict["t star"] = G_info_dict["distance"] / (1000.0 * G_info_dict["source velocity"])
        
        inits = [
            np.log(init_dict["seismic moment"]),
            np.log(init_dict["t star"])
        ]

        # bound
        bounds = (
            [np.log(init_dict["seismic moment"]/1e4),np.log(init_dict["t star"]/1e3)],
            [np.log(init_dict["seismic moment"]*1e4),np.log(init_dict["t star"]*1e3)],
        )

        # uncertainty
        if sigma_ln_spec is None:
            sigma_ln_spec = np.ones_like(freq)

        # estimation
        popt,pcov = curve_fit(
            lambda freq,ln_seismic_moment,ln_t_star:
                self._objective_function_for_fitting_single_event_single_spectrum_for_seismic_moment_and_t_star(
                    freq,
                    ln_seismic_moment,
                    ln_t_star,
                    corner_frequency,
                    raypath_segment_dict
                ),
            freq[mask],
            np.log(corrected_obs_spec)[mask],
            p0 = inits,
            sigma = sigma_ln_spec[mask],
            absolute_sigma = True,
            bounds = bounds,
            maxfev = 5000
            )

        estimated_seismic_moment = np.exp(popt[0])
        std_ln_seismic_moment = np.sqrt(pcov[0,0])
        one_sigma_seismic_moment_interval = [
            estimated_seismic_moment * np.exp(-std_ln_seismic_moment),
            estimated_seismic_moment * np.exp(std_ln_seismic_moment)
        ]

        estimated_t_star = np.exp(popt[1])
        std_ln_t_star = np.sqrt(pcov[1,1])
        one_sigma_t_star_interval = [
            estimated_t_star * np.exp(-std_ln_t_star),
            estimated_t_star * np.exp(std_ln_t_star)
        ]

        # convergence
        converge_seismic_moment = True
        if (estimated_seismic_moment < np.exp(bounds[0][0]) * 1.1) or (estimated_seismic_moment > np.exp(bounds[1][0]) * 0.9):
            converge_seismic_moment = False
        converge_t_star = True
        if (estimated_t_star < np.exp(bounds[0][1]) * 1.1) or (estimated_t_star > np.exp(bounds[1][1]) * 0.9):
            converge_t_star = False

        # theoretical
        D_term = self.Dif(freq,estimated_seismic_moment,corner_frequency)
        raypath_segment_dict["0"]["t star"] = estimated_t_star
        P_term = self.Pijf(freq,raypath_segment_dict)
        the_spec = np.exp(np.log(D_term) + np.log(R_term) + np.log(G_term) + np.log(P_term) + np.log(S_term))

        # residual
        res_spec = np.log(obs_spec) - np.log(the_spec)
        residual = np.sum(res_spec[mask]**2 / (2 * sigma_ln_spec[mask]**2)) / np.sum(mask)

        return {
            "frequency":freq,
            "observed spectrum":obs_spec,
            "theoretical spectrum":the_spec,
            "residual spectrum":res_spec,
            "mask":mask,
            "sigma":sigma_ln_spec,
            "residual":residual,
            "initial seismic moment":init_dict["seismic moment"],
            "initial t star":init_dict["t star"],
            "estimated seismic moment":estimated_seismic_moment,
            "estimated t star":estimated_t_star,
            "one sigma seismic moment interval":one_sigma_seismic_moment_interval,
            "one sigma t star interval":one_sigma_t_star_interval,
            "convergence seismic moment":converge_seismic_moment,
            "convergence t star":converge_t_star
        }

    def _objective_function_for_fitting_single_event_single_spectrum_for_seismic_moment_and_t_star(self,freq,ln_seismic_moment,ln_t_star,corner_frequency,raypath_segment_dict):
        seismic_moment = np.exp(ln_seismic_moment)
        t_star = np.exp(ln_t_star)

        D_term = self.Dif(freq,seismic_moment,corner_frequency)
        ln_D_term = np.log(D_term)

        raypath_segment_dict["0"]["t star"] = t_star
        P_term = self.Pijf(freq,raypath_segment_dict)
        ln_P_term = np.log(P_term)

        return ln_D_term + ln_P_term

    def fitting_single_event_pair_spectral_ratio(self,freq,obs_spec1,obs_spec2,sn_spec1,sn_spec2,init_dict,G_info_dict1,G_info_dict2,sigma_ln_spec1=None,sigma_ln_spec2=None):
        mask1 = (self.freq_band[0]<=freq) & (freq<=self.freq_band[1]) & (sn_spec1>=self.sn_threshold)
        if self.ignore_freq_band is not None:
            mask_ignore1 = (self.ignore_freq_band[0]<=freq) & (freq<=self.ignore_freq_band[1])
            mask1 &= ~mask_ignore1
        mask2 = (self.freq_band[0]<=freq) & (freq<=self.freq_band[1]) & (sn_spec2>=self.sn_threshold)
        if self.ignore_freq_band is not None:
            mask_ignore2 = (self.ignore_freq_band[0]<=freq) & (freq<=self.ignore_freq_band[1])
            mask2 &= ~mask_ignore2
        
        mask = mask1 & mask2

        # spectral ratio
        obs_spec_ratio = np.exp(np.log(obs_spec1) - np.log(obs_spec2))

        # initial
        if init_dict["seismic moment ratio"] is None:
            init_dict["seismic moment ratio"] = np.exp(np.median(np.log(obs_spec1)[mask][:5]) - np.median(np.log(obs_spec2)[mask][:5]))
        if init_dict["corner frequency 1"] is None and init_dict["corner frequency 2"] is None:
            G_term1 = self.Gij(
                G_info_dict1["distance"],
                G_info_dict1["source velocity"],
                G_info_dict1["source density"],
                receiver_velocity = G_info_dict1["receiver velocity"],
                receiver_density = G_info_dict1["receiver density"]
                )
            corrected_obs_spec1 = np.exp(np.log(obs_spec1) - np.log(G_term1))
            G_term2 = self.Gij(
                G_info_dict2["distance"],
                G_info_dict2["source velocity"],
                G_info_dict2["source density"],
                receiver_velocity = G_info_dict2["receiver velocity"],
                receiver_density = G_info_dict2["receiver density"]
                )
            corrected_obs_spec2 = np.exp(np.log(obs_spec2) - np.log(G_term2))
            seismic_moment_mean = np.exp((np.median(np.log(corrected_obs_spec1)[mask][:5]) + np.median(np.log(corrected_obs_spec2)[mask][:5])) / 2.0)
            seismic_moment1 = seismic_moment_mean * np.sqrt(init_dict["seismic moment ratio"])
            seismic_moment2 = seismic_moment_mean / np.sqrt(init_dict["seismic moment ratio"])
            init_dict["corner frequency 1"] = self.calculate_corner_frequency(seismic_moment1,1e6,G_info_dict1["source velocity"])
            init_dict["corner frequency 2"] = self.calculate_corner_frequency(seismic_moment2,1e6,G_info_dict2["source velocity"])

        inits = [
            np.log(init_dict["seismic moment ratio"]),
            np.log(init_dict["corner frequency 1"]),
            np.log(init_dict["corner frequency 2"])
        ]

        # bound
        bounds = (
            [np.log(init_dict["seismic moment ratio"]/1e4),np.log(init_dict["corner frequency 1"]/1e4),np.log(init_dict["corner frequency 2"]/1e4)],
            [np.log(init_dict["seismic moment ratio"]*1e4),np.log(init_dict["corner frequency 1"]*1e4),np.log(init_dict["corner frequency 2"]*1e4)]
        )

        # uncertainty
        if sigma_ln_spec1 is None:
            sigma_ln_spec1 = np.ones_like(freq)
        if sigma_ln_spec2 is None:
            sigma_ln_spec2 = np.ones_like(freq)
        sigma_ln_spec = np.sqrt(sigma_ln_spec1**2 + sigma_ln_spec2**2)
        
        # estimation
        popt,pcov = curve_fit(
            self._objective_function_for_fitting_single_event_pair_spectral_ratio,
            freq[mask],
            np.log(obs_spec_ratio)[mask],
            p0 = inits,
            sigma = sigma_ln_spec[mask],
            absolute_sigma = True,
            bounds = bounds,
            maxfev = 5000
        )

        estimated_seismic_moment_ratio = np.exp(popt[0])
        std_ln_seismic_moment_ratio = np.sqrt(pcov[0,0])
        one_sigma_seismic_moment_ratio_interval = [
            estimated_seismic_moment_ratio * np.exp(-std_ln_seismic_moment_ratio),
            estimated_seismic_moment_ratio * np.exp(std_ln_seismic_moment_ratio)
        ]
        estimated_corner_frequency1 = np.exp(popt[1])
        std_ln_corner_frequency1 = np.sqrt(pcov[1,1])
        one_sigma_corner_frequency1_interval = [
            estimated_corner_frequency1 * np.exp(-std_ln_corner_frequency1),
            estimated_corner_frequency1 * np.exp(std_ln_corner_frequency1)
        ]
        estimated_corner_frequency2 = np.exp(popt[2])
        std_ln_corner_frequency2 = np.sqrt(pcov[2,2])
        one_sigma_corner_frequency2_interval = [
            estimated_corner_frequency2 * np.exp(-std_ln_corner_frequency2),
            estimated_corner_frequency2 * np.exp(std_ln_corner_frequency2)
        ]

        # convergence
        converge_seismic_moment_ratio = True
        if (estimated_seismic_moment_ratio < np.exp(bounds[0][0]) * 1.1) or (estimated_seismic_moment_ratio > np.exp(bounds[1][0]) * 0.9):
            converge_seismic_moment_ratio = False
        converge_corner_frequency1 = True
        if (estimated_corner_frequency1 < np.exp(bounds[0][1]) * 1.1) or (estimated_corner_frequency1 > np.exp(bounds[1][1]) * 0.9):
            converge_corner_frequency1 = False
        converge_corner_frequency2 = True
        if (estimated_corner_frequency2 < np.exp(bounds[0][2]) * 1.1) or (estimated_corner_frequency2 > np.exp(bounds[1][2]) * 0.9):
            converge_corner_frequency2 = False

        # theoretical
        D_term1 = self.Dif(freq,1.0*estimated_seismic_moment_ratio,estimated_corner_frequency1)
        D_term2 = self.Dif(freq,1.0,estimated_corner_frequency2)
        the_spec_ratio = np.exp(np.log(D_term1) - np.log(D_term2))

        # residual
        res_spec_ratio = np.log(obs_spec_ratio) - np.log(the_spec_ratio)
        residual = np.sum(res_spec_ratio[mask]**2 / (2 * sigma_ln_spec[mask]**2)) / np.sum(mask)

        return {
            "frequency":freq,
            "observed spectral ratio":obs_spec_ratio,
            "theoretical spectral ratio":the_spec_ratio,
            "residual spectrum":res_spec_ratio,
            "mask":mask,
            "sigma":sigma_ln_spec,
            "residual":residual,
            "initial seismic moment ratio":init_dict["seismic moment ratio"],
            "initial corner frequency 1":init_dict["corner frequency 1"],
            "initial corner frequency 2":init_dict["corner frequency 2"],
            "estimated seismic moment ratio":estimated_seismic_moment_ratio,
            "estimated corner frequency 1":estimated_corner_frequency1,
            "estimated corner frequency 2":estimated_corner_frequency2,
            "one sigma seismic moment ratio interval":one_sigma_seismic_moment_ratio_interval,
            "one sigma corner frequency 1 interval":one_sigma_corner_frequency1_interval,
            "one sigma corner frequency 2 interval":one_sigma_corner_frequency2_interval,
            "convergence seismic moment ratio":converge_seismic_moment_ratio,
            "convergence corner frequency 1":converge_corner_frequency1,
            "convergence corner frequency 2":converge_corner_frequency2,
        }

    def _objective_function_for_fitting_single_event_pair_spectral_ratio(self,freq,ln_seismic_moment_ratio12,ln_corner_frequency1,ln_corner_frequency2):
        seismic_moment_ratio12 = np.exp(ln_seismic_moment_ratio12)
        seismic_moment1 = 1.0 * seismic_moment_ratio12
        seismic_moment2 = 1.0
        corner_frequency1 = np.exp(ln_corner_frequency1)
        corner_frequency2 = np.exp(ln_corner_frequency2)

        D_term1 = self.Dif(freq,seismic_moment1,corner_frequency1)
        D_term2 = self.Dif(freq,seismic_moment2,corner_frequency2)

        ln_ratio = np.log(D_term1) - np.log(D_term2)

        return ln_ratio

    def fitting_single_event_pair_spectral_ratio_with_t_star_difference(self,freq,obs_spec1,obs_spec2,sn_spec1,sn_spec2,init_dict,G_info_dict1,G_info_dict2,sigma_ln_spec1=None,sigma_ln_spec2=None):
        mask1 = (self.freq_band[0]<=freq) & (freq<=self.freq_band[1]) & (sn_spec1>=self.sn_threshold)
        if self.ignore_freq_band is not None:
            mask_ignore1 = (self.ignore_freq_band[0]<=freq) & (freq<=self.ignore_freq_band[1])
            mask1 &= ~mask_ignore1
        mask2 = (self.freq_band[0]<=freq) & (freq<=self.freq_band[1]) & (sn_spec2>=self.sn_threshold)
        if self.ignore_freq_band is not None:
            mask_ignore2 = (self.ignore_freq_band[0]<=freq) & (freq<=self.ignore_freq_band[1])
            mask2 &= ~mask_ignore2
        
        mask = mask1 & mask2

        # spectral ratio
        obs_spec_ratio = np.exp(np.log(obs_spec1) - np.log(obs_spec2))

        # initial
        if init_dict["seismic moment ratio"] is None:
            init_dict["seismic moment ratio"] = np.exp(np.median(np.log(obs_spec1)[mask][:5]) - np.median(np.log(obs_spec2)[mask][:5]))
        if init_dict["corner frequency 1"] is None and init_dict["corner frequency 2"] is None:
            G_term1 = self.Gij(
                G_info_dict1["distance"],
                G_info_dict1["source velocity"],
                G_info_dict1["source density"],
                receiver_velocity = G_info_dict1["receiver velocity"],
                receiver_density = G_info_dict1["receiver density"]
                )
            corrected_obs_spec1 = np.exp(np.log(obs_spec1) - np.log(G_term1))
            G_term2 = self.Gij(
                G_info_dict2["distance"],
                G_info_dict2["source velocity"],
                G_info_dict2["source density"],
                receiver_velocity = G_info_dict2["receiver velocity"],
                receiver_density = G_info_dict2["receiver density"]
                )
            corrected_obs_spec2 = np.exp(np.log(obs_spec2) - np.log(G_term2))
            seismic_moment_mean = np.exp((np.median(np.log(corrected_obs_spec1)[mask][:5]) + np.median(np.log(corrected_obs_spec2)[mask][:5])) / 2.0)
            seismic_moment1 = seismic_moment_mean * np.sqrt(init_dict["seismic moment ratio"])
            seismic_moment2 = seismic_moment_mean / np.sqrt(init_dict["seismic moment ratio"])
            init_dict["corner frequency 1"] = self.calculate_corner_frequency(seismic_moment1,1e6,G_info_dict1["source velocity"])
            init_dict["corner frequency 2"] = self.calculate_corner_frequency(seismic_moment2,1e6,G_info_dict2["source velocity"])
        if init_dict["t star difference"] is None:
            init_dict["t star difference"] = 0.0

        inits = [
            np.log(init_dict["seismic moment ratio"]),
            np.log(init_dict["corner frequency 1"]),
            np.log(init_dict["corner frequency 2"]),
            init_dict["t star difference"],
        ]

        bounds = (
            [np.log(init_dict["seismic moment ratio"]/1e4),np.log(init_dict["corner frequency 1"]/1e4),np.log(init_dict["corner frequency 2"]/1e4),-1.0],
            [np.log(init_dict["seismic moment ratio"]*1e4),np.log(init_dict["corner frequency 1"]*1e4),np.log(init_dict["corner frequency 2"]*1e4),1.0]
        )

        # uncertainty
        if sigma_ln_spec1 is None:
            sigma_ln_spec1 = np.ones_like(freq)
        if sigma_ln_spec2 is None:
            sigma_ln_spec2 = np.ones_like(freq)
        sigma_ln_spec = np.sqrt(sigma_ln_spec1**2 + sigma_ln_spec2**2)

        # estimation
        popt,pcov = curve_fit(
            self._objective_function_for_fitting_single_event_pair_spectral_ratio_with_t_star_difference,
            freq[mask],
            np.log(obs_spec_ratio)[mask],
            p0 = inits,
            sigma = sigma_ln_spec[mask],
            absolute_sigma = True,
            bounds = bounds,
            maxfev = 5000
        )

        estimated_seismic_moment_ratio = np.exp(popt[0])
        std_ln_seismic_moment_ratio = np.sqrt(pcov[0,0])
        one_sigma_seismic_moment_ratio_interval = [
            estimated_seismic_moment_ratio * np.exp(-std_ln_seismic_moment_ratio),
            estimated_seismic_moment_ratio * np.exp(std_ln_seismic_moment_ratio)
        ]
        estimated_corner_frequency1 = np.exp(popt[1])
        std_ln_corner_frequency1 = np.sqrt(pcov[1,1])
        one_sigma_corner_frequency1_interval = [
            estimated_corner_frequency1 * np.exp(-std_ln_corner_frequency1),
            estimated_corner_frequency1 * np.exp(std_ln_corner_frequency1)
        ]
        estimated_corner_frequency2 = np.exp(popt[2])
        std_ln_corner_frequency2 = np.sqrt(pcov[2,2])
        one_sigma_corner_frequency2_interval = [
            estimated_corner_frequency2 * np.exp(-std_ln_corner_frequency2),
            estimated_corner_frequency2 * np.exp(std_ln_corner_frequency2)
        ]
        estimated_t_star_difference = popt[3]
        std_t_star_difference = np.sqrt(pcov[3,3])
        one_sigma_t_star_difference_interval = [
            estimated_t_star_difference - std_t_star_difference,
            estimated_t_star_difference + std_t_star_difference
        ]

        # convergence
        converge_seismic_moment_ratio = True
        if (estimated_seismic_moment_ratio < np.exp(bounds[0][0]) * 1.1) or (estimated_seismic_moment_ratio > np.exp(bounds[1][0]) * 0.9):
            converge_seismic_moment_ratio = False
        converge_corner_frequency1 = True
        if (estimated_corner_frequency1 < np.exp(bounds[0][1]) * 1.1) or (estimated_corner_frequency1 > np.exp(bounds[1][1]) * 0.9):
            converge_corner_frequency1 = False
        converge_corner_frequency2 = True
        if (estimated_corner_frequency2 < np.exp(bounds[0][2]) * 1.1) or (estimated_corner_frequency2 > np.exp(bounds[1][2]) * 0.9):
            converge_corner_frequency2 = False
        converge_t_star_difference = True
        if (estimated_t_star_difference < bounds[0][3] * 1.1) or (estimated_t_star_difference > bounds[1][3] * 0.9):
            converge_t_star_difference = False
        t_star_width = bounds[1][3] - bounds[0][3]
        converge_t_star_difference = True
        if (estimated_t_star_difference <= bounds[0][3] + t_star_width * 0.1) or (estimated_t_star_difference >= bounds[1][3] - t_star_width * 0.1):
            converge_t_star_difference = False

        # theoretical
        the_spec_ratio = np.exp(self._objective_function_for_fitting_single_event_pair_spectral_ratio_with_t_star_difference(freq,popt[0],popt[1],popt[2],popt[3]))

        # residual
        res_spec_ratio = np.log(obs_spec_ratio) - np.log(the_spec_ratio)
        residual = np.sum(res_spec_ratio[mask]**2 / (2 * sigma_ln_spec[mask]**2)) / np.sum(mask)

        return {
            "frequency":freq,
            "observed spectral ratio":obs_spec_ratio,
            "theoretical spectral ratio":the_spec_ratio,
            "residual spectrum":res_spec_ratio,
            "mask":mask,
            "sigma":sigma_ln_spec,
            "residual":residual,
            "initial seismic moment ratio":init_dict["seismic moment ratio"],
            "initial corner frequency 1":init_dict["corner frequency 1"],
            "initial corner frequency 2":init_dict["corner frequency 2"],
            "initial t star difference":init_dict["t star difference"],
            "estimated seismic moment ratio":estimated_seismic_moment_ratio,
            "estimated corner frequency 1":estimated_corner_frequency1,
            "estimated corner frequency 2":estimated_corner_frequency2,
            "estimated t star difference":estimated_t_star_difference,
            "one sigma seismic moment ratio interval":one_sigma_seismic_moment_ratio_interval,
            "one sigma corner frequency 1 interval":one_sigma_corner_frequency1_interval,
            "one sigma corner frequency 2 interval":one_sigma_corner_frequency2_interval,
            "one sigma t star difference interval":one_sigma_t_star_difference_interval,
            "convergence seismic moment ratio":converge_seismic_moment_ratio,
            "convergence corner frequency 1":converge_corner_frequency1,
            "convergence corner frequency 2":converge_corner_frequency2,
            "convergence t star difference":converge_t_star_difference,
        }

    def _objective_function_for_fitting_single_event_pair_spectral_ratio_with_t_star_difference(self,freq,ln_seismic_moment_ratio12,ln_corner_frequency1,ln_corner_frequency2,t_star_difference):
        seismic_moment_ratio12 = np.exp(ln_seismic_moment_ratio12)
        seismic_moment1 = 1.0 * seismic_moment_ratio12
        seismic_moment2 = 1.0
        corner_frequency1 = np.exp(ln_corner_frequency1)
        corner_frequency2 = np.exp(ln_corner_frequency2)
        t_star_difference = t_star_difference

        D_term1 = self.Dif(freq,seismic_moment1,corner_frequency1)
        D_term2 = self.Dif(freq,seismic_moment2,corner_frequency2)

        ln_ratio = np.log(D_term1) - np.log(D_term2)
        ln_ratio += -np.pi * freq * t_star_difference

        return ln_ratio

    def fitting_multiple_event_pair_spectral_ratio(self,freq,obs_spec_list,sn_spec_list,init_dict,G_info_dict_list,sigma_ln_spec_list=None,event_pair_list=None):
        Nevent = len(obs_spec_list)

        if event_pair_list is None:
            event_pair_list = []
            for i in range(Nevent):
                for j in range(i+1,Nevent):
                    event_pair_list.append((i,j))

        mask_list = []
        for idx in range(Nevent):
            mask = (self.freq_band[0] <= freq) & (freq <= self.freq_band[1]) & (sn_spec_list[idx] >= self.sn_threshold)
            if self.ignore_freq_band is not None:
                mask_ignore = (self.ignore_freq_band[0] <= freq) & (freq <= self.ignore_freq_band[1])
                mask &= ~mask_ignore
            mask_list.append(mask)

        # valid pair & spectral ratio
        valid_pair_list = []
        pair_mask_list = []
        obs_spec_ratio_list = []
        for pair in event_pair_list:
            i,j = pair
            mask_pair = mask_list[i] & mask_list[j]
            valid_pair_list.append((i,j))
            pair_mask_list.append(mask_pair)
            obs_spec_ratio = np.exp(np.log(obs_spec_list[i]) - np.log(obs_spec_list[j]))
            obs_spec_ratio_list.append(obs_spec_ratio)

        if len(valid_pair_list) == 0:
            return None
        
        active_event_set = set()
        for i,j in valid_pair_list:
            active_event_set.add(i)
            active_event_set.add(j)
        active_event_list = sorted(list(active_event_set))
        Nevent_active = len(active_event_list)

        if Nevent_active == 0:
            return None

        # initial
        if init_dict["relative seismic moment list"] is None:
            initial_relative_seismic_moment_list = []
            for idx in range(Nevent):
                initial_relative_seismic_moment_list.append(np.exp(np.median(np.log(obs_spec_list[idx])[mask_list[idx]][:5])))
            initial_relative_seismic_moment_list = np.array(initial_relative_seismic_moment_list) / initial_relative_seismic_moment_list[0]
            init_dict["relative seismic moment list"] = initial_relative_seismic_moment_list
        if init_dict["corner frequency list"] is None:
            initial_seismic_moment_list = []
            for idx in range(Nevent):
                G_term = self.Gij(
                    G_info_dict_list[idx]["distance"],
                    G_info_dict_list[idx]["source velocity"],
                    G_info_dict_list[idx]["source density"],
                    receiver_velocity=G_info_dict_list[idx]["receiver velocity"],
                    receiver_density=G_info_dict_list[idx]["receiver density"],
                    )
                corrected_obs_spec = np.exp(np.log(obs_spec_list[idx]) - np.log(G_term))
                initial_seismic_moment_list.append(np.exp(np.median(np.log(corrected_obs_spec)[mask_list[idx]][:5])))
            seismic_moment_mean = np.exp(np.mean(np.log(initial_seismic_moment_list)))
            initial_corner_frequency_list = []
            for idx in range(Nevent):
                seismic_moment = seismic_moment_mean * init_dict["relative seismic moment list"][idx] / np.sum(init_dict["relative seismic moment list"])
                corner_frequency = self.calculate_corner_frequency(seismic_moment,1e6,G_info_dict_list[idx]["source velocity"])
                initial_corner_frequency_list.append(corner_frequency)
            init_dict["corner frequency list"] = initial_corner_frequency_list

        inits = []
        for idx in active_event_list:
            if idx == 0:
                continue
            inits.append(np.log(init_dict["relative seismic moment list"][idx]))
        for idx in active_event_list:
            inits.append(np.log(init_dict["corner frequency list"][idx]))

        # bound
        bounds_lower = []
        bounds_upper = []
        for idx in active_event_list:
            if idx == 0:
                continue
            bounds_lower.append(np.log(init_dict["relative seismic moment list"][idx]/1e4))
            bounds_upper.append(np.log(init_dict["relative seismic moment list"][idx]*1e4))
        for idx in active_event_list:
            bounds_lower.append(np.log(init_dict["corner frequency list"][idx]/1e4))
            bounds_upper.append(np.log(init_dict["corner frequency list"][idx]*1e4))
        bounds = (bounds_lower,bounds_upper)

        # uncertainty
        if sigma_ln_spec_list is None:
            sigma_ln_spec_list = [np.ones_like(freq) for _ in range(Nevent)]

        pair_sigma_list = []
        for i,j in valid_pair_list:
            sigma_pair = np.sqrt(sigma_ln_spec_list[i] ** 2 + sigma_ln_spec_list[j] ** 2)
            pair_sigma_list.append(sigma_pair)

        # estimation
        freq_all = []
        obs_spec_ratio_all = []
        pair_sigma_all = []
        for k,(i,j) in enumerate(valid_pair_list):
            mask = pair_mask_list[k]
            freq_all.append(freq[mask])
            obs_spec_ratio_all.append(np.log(obs_spec_ratio_list[k])[mask])
            pair_sigma_all.append(pair_sigma_list[k][mask])

        freq_all = np.concatenate(freq_all)
        obs_spec_ratio_all = np.concatenate(obs_spec_ratio_all)
        pair_sigma_all = np.concatenate(pair_sigma_all)

        self._current_network_info = {
            "Nevent":Nevent,
            "active event list":active_event_list,
            "valid pair list":valid_pair_list,
            "pair mask list":pair_mask_list,
            "freq":freq,
        }

        popt,pcov = curve_fit(
            self._objective_function_for_fitting_multiple_event_pair_spectral_ratio,
            freq_all,
            obs_spec_ratio_all,
            p0 = inits,
            sigma = pair_sigma_all,
            absolute_sigma = True,
            bounds = bounds,
            maxfev = 10000,
        )

        estimated_relative_seismic_moment_list = [None] * Nevent
        one_sigma_relative_seismic_moment_interval_list = [None] * Nevent
        converge_relative_seismic_moment_list = [None] * Nevent
        if 0 in active_event_set:
            estimated_relative_seismic_moment_list[0] = 1.0
            one_sigma_relative_seismic_moment_interval_list[0] = [1.0,1.0]
            converge_relative_seismic_moment_list[0] = True
        non_zero_active_events = [e for e in active_event_list if e != 0]
        for idx_pos,idx_event in enumerate(non_zero_active_events):
            estimated_relative_seismic_moment = np.exp(popt[idx_pos])
            estimated_relative_seismic_moment_list[idx_event] = estimated_relative_seismic_moment
            std_ln_relative_seismic_moment = np.sqrt(pcov[idx_pos,idx_pos])
            one_sigma_relative_seismic_moment_interval_list[idx_event] = [
                estimated_relative_seismic_moment * np.exp(-std_ln_relative_seismic_moment),
                estimated_relative_seismic_moment * np.exp(std_ln_relative_seismic_moment)
            ]
            low = np.exp(bounds[0][idx_pos])
            high = np.exp(bounds[1][idx_pos])
            if (estimated_relative_seismic_moment < low * 1.1) or (estimated_relative_seismic_moment > high * 0.9):
                converge_relative_seismic_moment_list[idx_event] = False
            else:
                converge_relative_seismic_moment_list[idx_event] = True

        estimated_corner_frequency_list = [None] * Nevent
        one_sigma_corner_frequency_interval_list = [None] * Nevent
        converge_corner_frequency_list = [None] * Nevent
        offset = len(non_zero_active_events)
        for idx_pos,idx_event in enumerate(active_event_list):
            estimated_corner_frequency = np.exp(popt[offset+idx_pos])
            estimated_corner_frequency_list[idx_event] = estimated_corner_frequency
            std_ln_corner_frequency = np.sqrt(pcov[offset+idx_pos,offset+idx_pos])
            one_sigma_corner_frequency_interval_list[idx_event] = [
                estimated_corner_frequency * np.exp(-std_ln_corner_frequency),
                estimated_corner_frequency * np.exp(std_ln_corner_frequency)
            ]
            low = np.exp(bounds[0][offset+idx_pos])
            high = np.exp(bounds[1][offset+idx_pos])
            if (estimated_corner_frequency < low * 1.1) or (estimated_corner_frequency > high * 0.9):
                converge_corner_frequency_list[idx_event] = False
            else:
                converge_corner_frequency_list[idx_event] = True

        active_converge_seismic_moment = [c for c in converge_relative_seismic_moment_list if c is not None]
        active_converge_corner_frequency = [c for c in converge_corner_frequency_list if c is not None]
        converge_relative_seismic_moment = np.all(active_converge_seismic_moment)
        converge_corner_frequency = np.all(active_converge_corner_frequency)

        # theoretical & residual
        theoretical_spectral_ratio_list = []
        residual_spectrum_list = []
        residual_list = []
        for k,(i,j) in enumerate(valid_pair_list):
            estimated_relative_seismic_moment1 = estimated_relative_seismic_moment_list[i]
            estimated_relative_seismic_moment2 = estimated_relative_seismic_moment_list[j]
            estimated_corner_frequency1 = estimated_corner_frequency_list[i]
            estimated_corner_frequency2 = estimated_corner_frequency_list[j]

            D_term1 = self.Dif(freq,estimated_relative_seismic_moment1,estimated_corner_frequency1)
            D_term2 = self.Dif(freq,estimated_relative_seismic_moment2,estimated_corner_frequency2)

            the_spec_ratio = np.exp(np.log(D_term1) - np.log(D_term2))
            theoretical_spectral_ratio_list.append(the_spec_ratio)

            res_spec_ratio = np.log(obs_spec_ratio_list[k]) - np.log(the_spec_ratio)
            residual_spectrum_list.append(res_spec_ratio)

            mask = pair_mask_list[k]
            sigma = pair_sigma_list[k]
            residual = np.sum(res_spec_ratio[mask]**2 / (2 * sigma[mask]**2)) / np.sum(mask)
            residual_list.append(residual)

        return {
            "frequency":freq,
            "event pair list":valid_pair_list,
            "observed spectral ratio list":obs_spec_ratio_list,
            "theoretical spectral ratio list":theoretical_spectral_ratio_list,
            "residual spectrum list":residual_spectrum_list,
            "pair mask list":pair_mask_list,
            "pair sigma list":pair_sigma_list,
            "residual list":residual_list,
            "initial relative seismic moment list":init_dict["relative seismic moment list"],
            "initial corner frequency list":init_dict["corner frequency list"],
            "estimated relative seismic moment list":estimated_relative_seismic_moment_list,
            "estimated corner frequency list":estimated_corner_frequency_list,
            "one sigma relative seismic moment interval list":one_sigma_relative_seismic_moment_interval_list,
            "one sigma corner frequency interval list":one_sigma_corner_frequency_interval_list,
            "convergence relative seismic moment":converge_relative_seismic_moment,
            "convergence corner frequency":converge_corner_frequency,
        }

    def _objective_function_for_fitting_multiple_event_pair_spectral_ratio(self,freq_all,*params):
        active_event_list = self._current_network_info["active event list"]
        valid_pair_list = self._current_network_info["valid pair list"]
        pair_mask_list = self._current_network_info["pair mask list"]
        freq = self._current_network_info["freq"]

        non_zero_active_events = [e for e in active_event_list if e != 0]
        seismic_moment_map = {0:1.0}
        for idx_pos,idx_event in enumerate(non_zero_active_events):
            seismic_moment_map[idx_event] = np.exp(params[idx_pos])

        corner_frequency_map = {}
        offset = len(non_zero_active_events)
        for idx_pos,idx_event in enumerate(active_event_list):
            corner_frequency_map[idx_event] = np.exp(params[offset+idx_pos])

        D_term_map = {}
        for idx_event in active_event_list:
            D_term_map[idx_event] = self.Dif(freq,seismic_moment_map[idx_event],corner_frequency_map[idx_event])

        ln_ratio_all = []
        for k,(i,j) in enumerate(valid_pair_list):
            mask = pair_mask_list[k]
            ln_ratio = np.log(D_term_map[i]) - np.log(D_term_map[j])
            ln_ratio_all.append(ln_ratio[mask])

        ln_ratio_all = np.concatenate(ln_ratio_all)

        return ln_ratio_all

def spectrum_smoothing(freq,spec,Nwindow,resampling=True,Nfreq=None,slog=True):
    freq_log = np.log10(freq)
    if Nfreq is None:
        Nfreq = len(freq)
    freq_log_new = np.linspace(freq_log.min(),freq_log.max(),Nfreq)
    freq_new = 10 ** freq_log_new

    if slog:
        interp_func = interp1d(freq_log,np.log10(spec),kind="linear",bounds_error=False,fill_value="extrapolate")
        spec_log_new = interp_func(freq_log_new)
        spec_log_new_smoothed = uniform_filter1d(spec_log_new,size=Nwindow,mode="nearest")
        spec_new_smoothed = 10 ** spec_log_new_smoothed
    else:
        interp_func = interp1d(freq_log,spec,kind="linear",bounds_error=False,fill_value="extrapolate")
        spec_new = interp_func(freq_log_new)
        spec_new_smoothed = uniform_filter1d(spec_new,size=Nwindow,mode="nearest")
    
    if resampling:
        return {
            "frequency":freq_new,
            "spectrum":spec_new_smoothed
        }
    else:
        if slog:
            back_interp = interp1d(np.log10(freq_new),np.log10(spec_new_smoothed),kind="linear",bounds_error=False,fill_value="extrapolate")
            spec_final = 10 ** back_interp(freq_log)
        else:
            back_interp = interp1d(np.log10(freq_new),spec_new_smoothed,kind="linear",bounds_error=False,fill_value="extrapolate")
            spec_final = back_interp(freq_log)
            
        return {
            "frequency":freq,
            "spectrum":spec_final
        }

# seismic moment, corner frequency, and t*
SSF = SourceSpectralFitting(
    frequency_band,
    SN_threshold,
    wave_type,
    "isotropic",
    source_model,
    None
)

# sensitivity function
freq_common = np.logspace(
    np.log10(frequency_band[0]),
    np.log10(frequency_band[1]),
    100
    )
df_sens_ori = pd.read_csv(f"sensitivity_Sawa2025.csv")
freq_sens = df_sens_ori["frequency"].values.astype(float)
real_s = df_sens_ori["real"].values.astype(float)
imag_s = (df_sens_ori["sign"].astype(str) + df_sens_ori["imaginary"].astype(str).str.replace("i","")).astype(float)
comp_sens = np.array(real_s + 1j*imag_s)
amp_sens = np.abs(comp_sens)
mask = (frequency_band[0] <= freq_sens) & (freq_sens <= frequency_band[1])
sens_spec = np.full(len(freq_common),np.exp(np.mean(np.log(amp_sens[mask]))))
freq_sens_ori_target = freq_sens[mask]
sens_ori_target = amp_sens[mask]
sens_target = sens_spec

# eGf event
event_info_dict = {}
with h5py.File("AE_spectra.h5","r") as f:
    for name in f:
        grp = f[name]
        experiment = grp.attrs["experiment"]
        if experiment != target_experiment:
            continue

        temperature = grp.attrs["temperature"]
        pressure = grp.attrs["pressure"]
        vs = grp.attrs["vs"]
        density = grp.attrs["density"]
        freq = grp["frequency"][:]
        Nspec = grp["noise"][:]
        Sspec = grp["signal"][:]

        SNspec = Sspec / Nspec
        mask = SNspec >= SN_threshold

        # condition
        if np.sum(mask) < len(mask) * SN_valid_fraction:
            continue

        event_info_dict[f"{name}"] = {
            "name":name,
            "mask":mask,
            "temperature":temperature,
            "pressure":pressure
        }

        # sort
        event_info_dict = dict(sorted(
                event_info_dict.items(),
                key = lambda x: (
                    x[1]["temperature"],
                    x[1]["pressure"],
                    x[1]["name"]
                )
            ))

max_temperature_difference = 20.0 # C
max_pressure_difference = 0.05e9 # Pa
min_eGf_number = 5
max_eGf_number = 10

# group
eGf_dict = {}
for idij_target in event_info_dict.keys():
    eGf_dict[idij_target] = []
    for idij_eGf in event_info_dict.keys():
        if idij_eGf == idij_target:
            continue
        
        mask_common = event_info_dict[idij_eGf]["mask"] & event_info_dict[idij_target]["mask"]
        if np.sum(mask_common) < len(mask_common) * SN_valid_fraction:
            continue
        
        temperature_diff = event_info_dict[idij_eGf]["temperature"] - event_info_dict[idij_target]["temperature"]
        pressure_diff = event_info_dict[idij_eGf]["pressure"] - event_info_dict[idij_target]["pressure"]
        if np.abs(temperature_diff) > max_temperature_difference:
            continue
        if np.abs(pressure_diff) > max_pressure_difference:
            continue
        
        eGf_dict[idij_target].append(idij_eGf)

# spectral ratio (joint inversion)
for idij_target in eGf_dict.keys():
    idij_eGf_candidate_list = eGf_dict[idij_target]
    if len(idij_eGf_candidate_list) < min_eGf_number:
        continue
    
    # target
    with h5py.File("AE_spectra.h5","r") as f:
        grp = f[idij_target]
        vs_target = grp.attrs["vs"]
        density_target = grp.attrs["density"]
        freq_target = grp["frequency"][:]
        Nspec_target = grp["noise"][:]
        Sspec_target = grp["signal"][:]

        SNspec_target = Sspec_target / Nspec_target
        mask_target = SNspec_target >= SN_threshold


    effective_value_target = calculate_effective_value(height/2.0,0.0,vs_target,density_target)

    G_info_dict_target = {
        "distance":distance,
        "source velocity":effective_value_target["vs"],
        "source density":effective_value_target["density"],
        "receiver velocity":None,
        "receiver density":None
    }

    # uncertainty
    std_obs_target = SSF.std_ln_Dobsijf(SNspec_target)
    std_att_target = np.sqrt(4.8 * 1e-16 * freq_target)
    var_target = std_obs_target**2 + 0.5 * std_att_target**2 # divided by factor 2.0 since pair-wise std_att should be distributed to both events
    sigma_target = np.sqrt(var_target)

    # eGf
    idij_eGf_list = []
    obs_spec_list = []
    sn_spec_list = []
    mask_list = []
    G_info_dict_list = []
    sigma_list = []
    for idij_eGf in idij_eGf_candidate_list:
        with h5py.File("AE_spectra.h5","r") as f:
            grp = f[idij_eGf]
            vs_eGf = grp.attrs["vs"]
            density_eGf = grp.attrs["density"]
            freq_eGf = grp["frequency"][:]
            Nspec_eGf = grp["noise"][:]
            Sspec_eGf = grp["signal"][:]

            SNspec_eGf = Sspec_eGf / Nspec_eGf
            mask_eGf = SNspec_eGf >= SN_threshold

        effective_value_eGf = calculate_effective_value(height/2.0,0.0,vs_eGf,density_eGf)

        G_info_dict_eGf = {
            "distance":distance,
            "source velocity":effective_value_eGf["vs"],
            "source density":effective_value_eGf["density"],
            "receiver velocity":None,
            "receiver density":None
        }

        # uncertainty
        std_obs_eGf = SSF.std_ln_Dobsijf(SNspec_eGf)
        std_att_eGf = np.sqrt(4.8 * 1e-16 * freq_eGf)
        var_eGf = std_obs_eGf**2 + 0.5 * std_att_eGf**2 # divided by factor 2.0 since pair-wise std_att should be distributed to both events
        sigma_eGf = np.sqrt(var_eGf)

        idij_eGf_list.append(idij_eGf)
        obs_spec_list.append(Sspec_eGf)
        sn_spec_list.append(SNspec_eGf)
        mask_list.append(mask_eGf)
        G_info_dict_list.append(G_info_dict_eGf)
        sigma_list.append(sigma_eGf)

    init_dict = {
        "relative seismic moment list":None,
        "corner frequency list":None,
    }


    # event selection
    flat_level_list = np.array([np.exp(np.median(np.log(obs_spec[mask])[:5])) for obs_spec,mask in zip(obs_spec_list,mask_list)])
    relative_flat_level_list = flat_level_list / np.exp(np.median(np.log(Sspec_target[mask_target])[:5]))

    valid = np.isfinite(np.log(relative_flat_level_list))
    if valid.sum() > max_eGf_number:
        goals = np.linspace(np.log(relative_flat_level_list)[valid].min(),np.log(relative_flat_level_list)[valid].max(),max_eGf_number)
        sel = []
        for g in goals:
            for k in np.argsort(np.abs(np.log(relative_flat_level_list) - g)):
                if valid[k] and k not in sel:
                    sel.append(k)
                    break
    else:
        sel = list(np.where(valid)[0])

    if len(sel) < min_eGf_number:
        continue

    idij_eGf_list = [idij_eGf_list[k] for k in sel]
    mask_list = [mask_target] + [mask_list[k] for k in sel]
    obs_spec_list = [Sspec_target] + [obs_spec_list[k] for k in sel]
    sn_spec_list = [SNspec_target] + [sn_spec_list[k] for k in sel]
    G_info_dict_list = [G_info_dict_target] + [G_info_dict_list[k] for k in sel]
    sigma_list = [sigma_target] + [sigma_list[k] for k in sel]

    # event pair
    event_pair_list = []
    for idx1 in range(len(idij_eGf_list)+1):
        for idx2 in range(idx1+1,len(idij_eGf_list)+1):
            event_pair_list.append((idx1,idx2))

    # estimation
    res = SSF.fitting_multiple_event_pair_spectral_ratio(freq_target,obs_spec_list,sn_spec_list,init_dict,G_info_dict_list,sigma_ln_spec_list=sigma_list,event_pair_list=event_pair_list)
    if res is None:
        continue

    estimated_relative_seismic_moment_list = res["estimated relative seismic moment list"]
    one_sigma_relative_seismic_moment_interval_list = res["one sigma relative seismic moment interval list"]
    estimated_corner_frequency_list = res["estimated corner frequency list"]
    one_sigma_corner_frequency_interval_list = res["one sigma corner frequency interval list"]

    estimated_corner_frequency_target = estimated_corner_frequency_list[0]
    one_sigma_corner_frequency_target_interval = one_sigma_corner_frequency_interval_list[0]

    if np.isinf(one_sigma_corner_frequency_target_interval[1]):
        continue

    # term
    R_info_dict_target = {
        "mode":"ln amplitude",
        "term":"far",
        "theta":None,
        "phi":None
    }
    G_info_dict_target = {
        "distance":distance,
        "source velocity":effective_value_target["vs"],
        "source density":effective_value_target["density"],
        "receiver velocity":None,
        "receiver density":None
    }
    raypath_segment_dict_target = {
        "0":{
            "length":distance,
            "velocity at center":effective_value_target["vs"],
            "frequency":freq_target,
            "t star":None,
        }
    }
    S_info_dict_target = None

    # uncertainty
    std_obs_target = SSF.std_ln_Dobsijf(SNspec_target)
    std_rad_target = SSF.std_ln_Rij(term="far")
    std_geo_target = np.sqrt(0.09)
    std_sen_ori_target = SSF.std_ln_Sjf(
        freq_sens_ori_target,sens_ori_target,
        interpolate_spectrum(freq_target,sens_target,freq_sens_ori_target,log="True",extrapolate_mode="gradient")
        )
    res_target = spectrum_smoothing(freq_sens_ori_target,std_sen_ori_target,25,resampling=True,Nfreq=1000,slog=True)
    std_sen_target = interpolate_spectrum(res_target["frequency"],res_target["spectrum"],freq_target,log="True",extrapolate_mode="gradient")

    var_target = std_obs_target**2 + std_rad_target**2 + std_geo_target**2 + std_sen_target**2
    sigma_target = np.sqrt(var_target)

    init_dict_target = {
        "seismic moment":None,
        "t star":None
        }

    # monte carlo
    sigma_ln_corner_frequency = np.log(one_sigma_corner_frequency_target_interval[1]/one_sigma_corner_frequency_target_interval[0]) / 2.0
    if np.isinf(sigma_ln_corner_frequency):
        continue
    if sigma_ln_corner_frequency > 100:
        continue
    rng = np.random.default_rng(0)
    resampled_corner_frequency_target_candidate_list = np.exp(
        rng.normal(
            np.log(estimated_corner_frequency_target),
            sigma_ln_corner_frequency,
            size = 1000)
        )

    # estimation
    resampled_corner_frequency_target_list = []
    estimated_seismic_moment_target_list = []
    one_sigma_seismic_moment_target_interval_list = []
    estimated_t_star_target_list = []
    one_sigma_t_star_target_interval_list = []
    for resampled_corner_frequency_target_candidate in resampled_corner_frequency_target_candidate_list:
        res_target = SSF.fitting_single_event_single_spectrum_for_seismic_moment_and_t_star(
            freq_target,Sspec_target,SNspec_target,resampled_corner_frequency_target_candidate,
            init_dict_target,
            R_info_dict_target,G_info_dict_target,
            raypath_segment_dict_target,S_info_dict_target,
            sigma_ln_spec = sigma_target
        )

        if res_target is None:
            continue

        estimated_seismic_moment_target = res_target["estimated seismic moment"]
        one_sigma_seismic_moment_target_interval = res_target["one sigma seismic moment interval"]
        estimated_t_star_target = res_target["estimated t star"]
        one_sigma_t_star_target_interval = res_target["one sigma t star interval"]

        resampled_corner_frequency_target_list.append(resampled_corner_frequency_target_candidate)
        estimated_seismic_moment_target_list.append(estimated_seismic_moment_target)
        one_sigma_seismic_moment_target_interval_list.append(one_sigma_seismic_moment_target_interval)
        estimated_t_star_target_list.append(estimated_t_star_target)
        one_sigma_t_star_target_interval_list.append(one_sigma_t_star_target_interval)
    
    if len(resampled_corner_frequency_target_list) == 0:
        continue

    estimated_seismic_moment_target = np.exp(np.mean(np.log(estimated_seismic_moment_target_list)))
    std_ln_seismic_moment_target_list = np.array([np.log(u/l)/2.0 for l,u in one_sigma_seismic_moment_target_interval_list])
    std_ln_estimated_seismic_moment_target = np.sqrt(np.std(np.log(estimated_seismic_moment_target_list))**2 + np.mean(std_ln_seismic_moment_target_list**2)) # √(Var[lnMo] + E[Var[lnMo]])
    one_sigma_seismic_moment_target_interval = [
        estimated_seismic_moment_target * np.exp(-std_ln_estimated_seismic_moment_target),
        estimated_seismic_moment_target * np.exp(+std_ln_estimated_seismic_moment_target),
    ]
    estimated_t_star_target = np.exp(np.mean(np.log(estimated_t_star_target_list)))
    std_ln_t_star_target_list = np.array([np.log(u/l)/2.0 for l,u in one_sigma_t_star_target_interval_list])
    std_ln_estimated_t_star_target = np.sqrt(np.std(np.log(estimated_t_star_target_list))**2 + np.mean(std_ln_t_star_target_list**2)) # √(Var[lnMo] + E[Var[lnMo]])
    one_sigma_t_star_target_interval = [
        estimated_t_star_target * np.exp(-std_ln_estimated_t_star_target),
        estimated_t_star_target * np.exp(+std_ln_estimated_t_star_target),
    ]

    print(idij_target)
    print(estimated_seismic_moment_target)
    print(estimated_corner_frequency_target)
    print(estimated_t_star_target)

    break
