import numpy as np
import scipy
import scipy.signal
import scipy.fft as scifft

def PLHRfilter(sig, config, logger, fs=40000.):
    '''
    DO NOT BELIEVE THAT IT ALWAYS FILTERS ALL LINES AS YOUR WISH. IT CAN BE
    DISTURBED BY YOUR OWN NOISE, SUDDEN CHANGES IN PLHR FREQUENCIES,
    GEOPHYSICAL REASONS (!!!), ELF TRANSMITTER HARMONICS AND NUMEROUS NOT CLEARLY
    RECOGNIZED REASONS......
    '''
    filtermode = config.get("filtermode", 1)
    PLHRmaxline = config.get("plhrmaxline", 8500)
    checkband = config.get("checkband", 7)
    PLchecklines = config.get("plchecklines", [150,300,550,572,575,739,750,950,1350,1450,1550,1650,1750,1850,2150,2250,2350,2400,2450,2550,2650,2750,2850,2950,3150,3250,3350,3450,3550,3750,3850])
    maxmeanratio = config.get("maxmeanratio", 2.5)
    prevcorrfactor = config.get("prevcorrfactor", 1)
    taperingband = config.get("taperingband", 10)
    rejectbeeta = config.get("rejectbeeta", 20)
    correctPLHRfilterlosses = config.get("correctplhrfilterlosses", 1)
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
    # Only the nominal frequencies in plchecklines are checked/notched; the
    # filtermode/checkband/prevcorrfactor/correctplhrfilterlosses/plhrmaxline
    # options are currently not implemented.
    
    Pfft = scifft.fft(sig)
    Pfft2 = np.abs(Pfft)**2
    dF = fs / len(sig)
    dF_half = dF / 2.
    taperstep = 2*int((0.5*(taperingband)/dF))
    logger.debug(f'FFTLEN={len(sig)},dF={dF},taperstep:{taperstep}')

    
    
    
       
    for i, f in enumerate(PLchecklines):
        center_ind = int(round(f / dF))
        if center_ind >= len(sig) // 2:
            logger.warning(f'Warning: Frequency {f} out of bounds or not found.')
            continue
        f0 = center_ind - taperstep // 2
        f1 = center_ind + taperstep // 2 + 1
        logger.debug(f'Checking line at f={f} ({f0}-{f1}) Hz')
        #checkbandpower[i, 0:(f1-f0)] = Pfft2[f0:f1]
        if np.max(Pfft2[f0:f1])/np.mean(Pfft2[f0:f1]) > maxmeanratio:
            #Pcorrfactor.append(checkbandcenterind(PLcheck)-halfbandstep+maxcheckbandind(PLcheck))*PLdeltafreq/PLchecklines(PLcheck)# forming correction factor
            PLrejectwindow=1.-(scipy.signal.windows.kaiser((f1-f0),rejectbeeta))
            Pfft[f0:f1] *= PLrejectwindow
            Pfft[len(Pfft)-f1+1:len(Pfft)-f0+1] *= PLrejectwindow
    
    vlfdata = scifft.ifft(Pfft)
    
    return vlfdata