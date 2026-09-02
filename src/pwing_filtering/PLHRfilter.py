import numpy as np
import scipy
import scipy.signal
import scipy.fft as scifft

def PLHRfilter(sig, fs=40000.):
    debug = False
    '''
    DO NOT BELIEVE THAT IT ALWAYS FILTERS ALL LINES AS YOUR WISH. IT CAN BE
    DISTURBED BY YOUR OWN NOISE, SUDDEN CHANGES IN PLHR FREQUENCIES,
    GEOPHYSICAL REASONS (!!!), ELF TRANSMITTER HARMONICS AND NUMEROUS NOT CLEARLY
    RECOGNIZED REASONS......
    '''
    filtermode=1      # if==1 50Hz interval (all harmonics),if==2 100Hz interval (odd harmonics) up to PLHRmaxline
                  # filtermode =2 is usually a better selection
    PLHRmaxline=8500  # Maximum powerline line frequency to be filtered   
    checkband=7       # bandwidth in Hz reserved around nominal harmonic frequencies for 
                  # measuring the true frequencies

    PLchecklines=[150,300,550,572,575,739,750,950,1350,1450,1550,1650,1750, \
              1850,2150,2250,2350,2400,2450,2550,2650,2750,2850,2950, \
              3150,3250,3350,3450,3550,3750,3850]
         
    maxmeanratio=2.5    # parameter, which tests "PLHR checkline SNR". It should be somewether e.g. between 1.4 to 2.5
                    # The bigger "maxmeanratio", the higher SNR is demanded before the individual lines are used in
                    # determination of the PLHR frequencies.
    prevcorrfactor=1   # Helps sometimes getting proper start in the beginning of measurement and in noisy cases                    
# 
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

#  SETTING THE BANDWIDTH and shape OF THE NOTCH FIRLTERS IN POWERLINE FILTERING
                    

    taperingband=10    # Total bandwidth (Hz)used in individual notch filters, Suitable values e.g. between 10-30 Hz (!)
    rejectbeeta=20    # defines tapering shape (beeta parameter in kaiser window, which  cotrols the shape),
                   # suitable values 10-100, depends also on taperingband ;
                    
    correctPLHRfilterlosses=1  # if==1  corrects the power losses caused by powerline filtering.                 
                          # NOTE: SHOULD NORMALLY BE ALWAYS ==1
    '''
    %
    % Checking the real powerline frequency and making correction to the
    % nominal ones. Without this the powerline harmonic filtering is nonsense.
    % The assumption is after this that the mean frequency obtained from the
    % computation is really constant enough in timescale of "blockduration"
    % parameter given in the analysis control, and short term frequency
    % variations do not wander outside the notch filter rejection frequencies.
    % Notch filters is firned below 
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    '''   
# defining powerline harmonic frequencies to be filtered
    startfreq=50
    if filtermode==1:
        deltaPLH=50
    elif filtermode==2:
        deltaPLH=100
    if np.max(PLchecklines) < PLHRmaxline:
        PLHRmaxline = np.max(PLchecklines)
    
    Pfft = scifft.fft(sig)
    Pfft2 = np.abs(Pfft)**2
    dF = fs / len(sig)
    dF_half = dF / 2.
    taperstep = 2*int((0.5*(taperingband)/dF))
    if debug:
        print(f'FFTLEN={len(sig)},dF={dF},taperstep:{taperstep}')

    
    
    
       
    for i, f in enumerate(PLchecklines):
        center_ind = int(round(f / dF))
        if center_ind >= len(sig) // 2:
            print(f'Warning: Frequency {f} out of bounds or not found.')
            continue
        f0 = center_ind - taperstep // 2
        f1 = center_ind + taperstep // 2 + 1
        if debug:
            print(f'Checking line at f={f} ({f0}-{f1}) Hz')
        #checkbandpower[i, 0:(f1-f0)] = Pfft2[f0:f1]
        if np.max(Pfft2[f0:f1])/np.mean(Pfft2[f0:f1]) > maxmeanratio:
            #Pcorrfactor.append(checkbandcenterind(PLcheck)-halfbandstep+maxcheckbandind(PLcheck))*PLdeltafreq/PLchecklines(PLcheck)# forming correction factor
            PLrejectwindow=1.-(scipy.signal.windows.kaiser((f1-f0),rejectbeeta))
            Pfft[f0:f1] *= PLrejectwindow
            Pfft[len(Pfft)-f1+1:len(Pfft)-f0+1] *= PLrejectwindow
    
    vlfdata = scifft.ifft(Pfft)
    
    return vlfdata