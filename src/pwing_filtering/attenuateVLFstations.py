import numpy as np
import scipy
import scipy.signal
import scipy.fft as scifft

def attenuateVLFstations(sig, config, logger, fs=40000.):
    debug = config.get("debug", False)
    VLFfreqlowlim = config.get("vlffreqlowlim", 14990)
    vzero1 = config.get("vzero1", 0)
    vtaplen1 = config.get("vtaplen1", 300)
    vbeeta1 = config.get("vbeeta1", 4)
    vzero2 = config.get("vzero2", 3)
    vtaplen2 = config.get("vtaplen2", 120)
    vbeeta2 = config.get("vbeeta2", 3)
    SPECIALfreqhighlim = config.get("specialfreqhighlim", 4000)
    vzero3 = config.get("vzero3", 0)
    vtaplen3 = config.get("vtaplen3", 4)
    vbeeta3 = config.get("vbeeta3", 4)
    VLFstationlist = config.get("vlfstationlist", [150,250,300,350,400,543,550,572,650,739,848,944,1143,1146,1154,1240,1249,1450,1545,1850,2050,2346,2356,2394,2947,3309,3166,3462,3471,3757,11890,11905,11920,12090,12630,12649,12670,14500,14860,14881,14900,15840,16250,16400,16550,17950,18080,18340,19580,19880,20250,20600,20900,21070,21130,21440,21760,22100,22600,23370,23490,23590,23690,24000,24810,25200,26700,29700,30070,30170,35600,37500,38000])
    
    # take signal as complex series and calculate spectrum from the full length
    Pfft = scifft.fft(sig)
    #Pfft2 = np.real(Pfft * np.conjugate(Pfft))
    Freqmax = fs / 2.0
    dF = fs / len(sig)
    #dF_half = dF / 2.
    
    for f in VLFstationlist:
        if f >= Freqmax:
            if debug:
                logger.debug(f'Max. freq={Freqmax} exceeded ({f})')
            break
        find = int(f / dF)
        if debug:
            logger.debug(f'VLF transmitter at f={f} Hz')
        if f > VLFfreqlowlim:
            zerovec = None # Hz
            winlen = 300 # Hz
            beeta = 4 # Kaiser koeficient
        elif f > SPECIALfreqhighlim:
            zerovec = 3 # Hz
            winlen = 120 # Hz
            beeta = 3
        else:
            zerovec = None # Hz
            winlen = 4 # Hz
            beeta = 4
        winsize = int(np.round(winlen / dF))
        if zerovec:
            zerosize = int(np.round(zerovec / dF))
        else:
            zerosize = 0
        kaiser = 1. - scipy.signal.windows.kaiser(winsize, beeta)
        if zerosize:
            win = np.array(np.concatenate((kaiser[0:winsize//2], np.zeros((zerosize), dtype='double'), 
                              kaiser[winsize//2:])))
        else:
            win = kaiser
        if debug:
            logger.debug(f'Find:{find}, winsize={winsize}, zerosize={zerosize}')
        # adaptive peak max seeker
        # tfind = np.argmax(np.abs(Pfft[find - winsize // 2: find + winsize // 2 + 1]))
        # if tfind != winsize // 2:
        #    if debug:
        #        print(f'Stronger peak found @ {Freq[find + tfind - winsize // 2]} for VLF @ f={f}')
        #    find = find + tfind - winsize // 2
                          
        f0 = int(find - winsize // 2 - zerosize // 2)
        f1 = int(find + winsize // 2 + zerosize // 2)
        if debug:
            logger.debug(f'F boundaries at {f0} and {f1}')
        winsize = len(win)
        Pfft[f0:f0+winsize] *= win
        Pfft[len(Pfft)-f0-winsize+1:len(Pfft)-f0+1] *= win

    vlfdata = scifft.ifft(Pfft)

    return vlfdata
        