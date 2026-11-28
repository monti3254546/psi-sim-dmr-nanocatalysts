from matplotlib import lines
import numpy as np
import os
import tifffile as tiff
import scipy as sp
import matplotlib.pyplot as plt
import copy


#REFERENCE IMPORT
#Moritz Path
#referencePath = "/Users/moritz/Library/Mobile Documents/com~apple~CloudDocs/Studium/Semester 5/Schlussprojekt/psi-sim-dmr-nanocatalysts/activeRefs/"
#Samuel path
referencePath = "C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\activeRefs\\ni_ctm4xas_spectra"

#Import of csv file spectra
reffiles = sorted(os.listdir(referencePath))

#Import of txt file spectra
reffiles = sorted(os.listdir(referencePath))
first=True
run = "ni"
refs = []
ref_energies = []
ref_names = []
for i in reffiles:
    if i.endswith(".txt") and run in i:
        ref = np.loadtxt(
            os.path.join(referencePath, i),
            delimiter=",",
            skiprows=0
        )
#12.8 ev shift for ni spectra, Ru spectra need to be checked again
        ref_energies.append(ref[:, 0] + 14)  #energy grid. shift systematic error of 14 eV
        refAppend = ref[:, 1]   #spectra
        refAppend -= np.min(refAppend)
        #refAppend /= np.max(refAppend)
        refs.append(refAppend)
        ref_names.append(i)
        print(i)


for i in range(len(refs)):
    refs[i] = sp.ndimage.gaussian_filter(refs[i], sigma = 45)   #sigma = 45 seems to yield a similar degree of detail to the data --> best for fitting
#     plt.plot(ref_energies[i], refs[i])
# plt.show()


#interpolate to 0.2 eV grid, aligned to a .0 grid (i.e. 1, 1.2, 1.4, 1.6, ...)
for i in range(len(refs)):  #E_ref is the energy grid of the ref spectrum, ref the spectrum itself
    newAxisStart = round(min(ref_energies[i]) * 5) / 5
    newAxisEnd = round(max(ref_energies[i]) * 5) / 5
    newAxis = np.arange(newAxisStart, newAxisEnd, 0.2)
    ref_interp = np.interp(
        newAxis, #resample refs to 0.2 eV steps
        ref_energies[i],
        refs[i]
    )
    refs[i] = ref_interp
    ref_energies[i] = newAxis

refEnergyRanges = []   #use this to prevent shifting peaks out of the spectrum
for i in range(len(ref_energies)):  #loop through the energy axis of all ref spectra
    refEnergyRanges.append([min(ref_energies[i]), max(ref_energies[i])])
refEnergyRanges = np.array(refEnergyRanges)

lowerBoundRefs = np.min(refEnergyRanges)
upperBoundRefs = np.max(refEnergyRanges)

globRefEnergy = np.arange(0, 1000, 0.2)  #USE THIS FROM NOW ON, ITS GLOBAL FOR ALL REFERENCE SPECTRA
print(globRefEnergy)
for i in range(len(refs)):
    padLeft = int(round((min(ref_energies[i]) - 0) * 5))
    padRight = int(round((999.8 - max(ref_energies[i])) * 5))
    refs[i] = np.pad(refs[i], (padLeft, padRight), mode = "constant", constant_values = 0)


#DATA IMPORT
#Data path for Moritz
#datapath = "/Users/moritz/Library/Mobile Documents/com~apple~CloudDocs/Studium/Semester 5/Schlussprojekt/20260918_Ni_Ru_AbsorptionSpectrum v5-real/"
#Data path for Samuel
datapath= "E:\\20260918_Ni_Ru_AbsorptionSpectrum v5-real\\"
#Path for new LCF data
LCF_datapath="C:\\Users\\Samuel_Uni\\psi-sim-dmr-nanocatalysts\\LCF_results_L3_only"
# datafolders = [
#     name for name in os.listdir(datapath)
#     if os.path.isdir(os.path.join(datapath, name))
# ]
# Specify your single target folder name here (must exist inside `datapath`)
# target_folder = "E:\\20260918_Ni_Ru_AbsorptionSpectrum v5-real\\20260918_1779_AbsortionSpectrum"  

# datafolders = [target_folder]

for i in range(1):
    # sample_id = datafolders[i][9:13]
    # try:
    #     path = os.path.join(datapath, datafolders[i])
    #     tiffpath = os.path.join(path + "/energy-corrected")
    #     datafiles = sorted(os.listdir(tiffpath))
    # except FileNotFoundError:
    #     print("no background correction yet, continuing")
    #     continue
    # if len(datafiles) < 5:
    #     print("scan aborted, continuing")
    #     continue
    tiffpath="E:\\20260918_Ni_Ru_AbsorptionSpectrum v5-real\\20260918_1753_AbsortionSpectrum\\energy-corrected"
    datafiles=sorted(os.listdir(tiffpath))
    data = []
    energies = []


    for j in range(len(datafiles)):
        #datafiles[j].startswith('._") required on Windows
        if not datafiles[j].startswith("._") and (datafiles[j].endswith(".tif") or datafiles[j].endswith(".tiff")):
            data.append(
                tiff.imread(
                    os.path.join(tiffpath, datafiles[j])
                ).astype(float)
            )
            energies.append(float(datafiles[j][-10:-5]))


    data = np.array(data)
    energies = np.array(energies)
    if run == "ni" and np.any(energies < 600): continue
    elif run == "ru" and np.any(energies > 600): continue

    mask = ((globRefEnergy >= np.min(energies) - 0.0001) & (globRefEnergy <= np.max(energies) + 0.0001))  #discard any ref spectra regions that are not in our data
    refs_temp = np.column_stack(refs)[mask, :]
    
    energy_peaks_range=[(864, 875)]#only Ni L3 edge; Ru energy-ranges: (463.5, 471.5), (485.5, 492.5),
    # 1. Compute mask ONCE outside the spatial loops (start with False)
    mask = np.zeros_like(energies, dtype=bool)
    for low, high in energy_peaks_range:
        mask |= ((energies >= low) & (energies <= high))

    # 2. Slice reference spectra ONCE to match masked dimensions
    refs_masked = refs_temp[mask, :]
    # Initialize output array
    coeffs = np.zeros((len(ref_names), data.shape[1], data.shape[2]))

    # 3. Perform LCF loop over spatial pixels
    for m in range(data.shape[1]):
        for n in range(data.shape[2]):
        # Extract and mask target pixel spectrum
            target_masked = data[mask, m, n]
        
            # Non-negative least squares fit
            coefficients, _ = sp.optimize.nnls(refs_masked, target_masked)
        
            # Store coefficients
            coeffs[:, m, n] = coefficients

            #fitted = refs @ coefficients
            #plt.plot(energies, target)
            #plt.plot(globRefEnergy, fitted)
            #print(coefficients)
            #plt.show()
            
    # Calculate ratio maps
    for k in range(coeffs.shape[0]):
        coeffs[k, :, :] = np.clip(coeffs[k, :, :], 0, np.percentile(coeffs[k, :, :], 99.9))
        #plt.imsave(datapath + f"oxideMaps/{sample_id}_map_{ref_names[k]}.png", coeffs[k, :, :])
    
    #simple clipping mask for ni2+ maps to make it human readable
    #coeffs[0,:,:]=np.clip(coeffs[0,:,:],np.max(coeffs[0,:,:])*0.1,np.max(coeffs[0,:,:]*0.9))
    k_0=0#coefficient 0
    k_1=1#coefficient 1
    k_2=2#coefficient 2
    # if first:
    #         print("select coefficients to plot")
    #         input(k_1)
    #         input(k_2)
    #         first=False
    #If this idea does not work, just set values below a certain threshold to 0.
    #coeffs[0,:,:][coeffs[0,:,:]<np.max(coeffs[0,:,:])*0.025]=0 #try 0.05 or 0.1 
    #ni1
    coeffs[k_0,:,:][coeffs[k_0,:,:]<np.max(coeffs[k_0,:,:])*0.1]=0
    #ni2
    coeffs[k_1,:,:][coeffs[k_1,:,:]<np.max(coeffs[k_1,:,:])*0.1]=0
    #ni3
    coeffs[k_2,:,:][coeffs[k_2,:,:]<np.max(coeffs[k_2,:,:])*0.1]=0

    #coeffs[0,:,:][(coeffs[0,:,:] < p10) | (coeffs[0,:,:] > p90)] = 0
    sum_coeff=coeffs[k_1,:,:]+coeffs[k_2,:,:]+coeffs[k_0,:,:]
    #would it be required to include coefficient 0 
    #plotting ratios by dividing through the sum of coefficients from both maps
    #masking based on total signal
    # Check how many pixels have non-zero values in BOTH coefficients simultaneously
    # overlap_pixels = np.zeros([coeffs.shape[1],coeffs.shape[2]])
    # overlap_pixels[:,:][((coeffs[k_1, :, :] > 0) & (coeffs[k_2, :, :] > 0))] = 1
    #Coefficient value must be larger than 25% of the maximum value of the respective coefficient map to be considered for ratio calculation
    ratio_k_0 = np.where(coeffs[k_0,:,:]>0.25*np.max(coeffs[k_0,:,:]), np.divide(coeffs[k_0,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0), 0)
    ratio_k_1 = np.where(coeffs[k_1,:,:]>0.25*np.max(coeffs[k_1,:,:]), np.divide(coeffs[k_1,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0), 0)
    ratio_k_2 = np.where(coeffs[k_2,:,:]>0.25*np.max(coeffs[k_2,:,:]), np.divide(coeffs[k_2,:,:], sum_coeff, out=np.zeros_like(sum_coeff), where=sum_coeff != 0), 0)

    #plotting ratios by using logartihmic scale
    #ni_ratio = np.log10(coeffs[1, :, :] / coeffs[2, :, :])  # ni 3 over ni2

    # fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    # for i in range(3):
    #    im = axes[i].imshow(maps[i])
    #    axes[i].set_title(titles[i])
    #    fig.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

    # plt.tight_layout()
    # plt.close()

    # # #For Mac
    # plt.imsave(LCF_datapath + f"{sample_id}_map_ni2.png", coeffs[0, :, :])
    # plt.imsave(LCF_datapath + f"{sample_id}_map_ni3.png", coeffs[1, :, :])
    # plt.imsave(LCF_datapath + f"{sample_id}_map_ni2-3.png", ni_ratio)
    # #For Windows
    
    #for multiple plots
    fig, ax=plt.subplots(2,3,figsize=(12,4))
    im1=ax[0,0].imshow(coeffs[k_0,:,:])
    ax[0,0].title.set_text(f"Ni[{k_0+1}+]")
    im2=ax[0,1].imshow(coeffs[k_1,:,:])
    ax[0,1].title.set_text(f"Ni[{k_1+1}+]")
    im3=ax[0,2].imshow(coeffs[k_2,:,:])
    ax[0,2].title.set_text(f"Ni[{k_2+1}+]")
    im4=ax[1,0].imshow(ratio_k_1)
    ax[1,0].title.set_text(f"Ni[{k_1+1}+] / coefficients")
    im5=ax[1,1].imshow(ratio_k_2)
    ax[1,1].title.set_text(f"Ni[{k_2+1}+] / coefficients")
    im6=ax[1,2].imshow(ratio_k_0)
    ax[1,2].title.set_text(f"Ni[{k_0+1}+] / coefficients")
    fig.suptitle(f"{sample_id}")
    #im3 needs to be replaced afterwards
    fig.colorbar(im1,ax=ax[0,0],fraction=0.046,pad=0.04)
    fig.colorbar(im2,ax=ax[0,1],fraction=0.046,pad=0.04)
    fig.colorbar(im3,ax=ax[0,2],fraction=0.046,pad=0.04)
    fig.colorbar(im4,ax=ax[1,0],fraction=0.046,pad=0.04)
    fig.colorbar(im5,ax=ax[1,1],fraction=0.046,pad=0.04)
    fig.colorbar(im6,ax=ax[1,2],fraction=0.046,pad=0.04)
    #for single plot
    # fig,ax=plt.subplots(figsize=(4,4))
    # ax.imshow(coeffs[0,:,:])
    # ax.title.set_text(f"{sample_id} (Ni2+)")
    # fig.colorbar(ax.imshow(coeffs[0,:,:]),ax=ax,fraction=0.046,pad=0.04)
    plt.tight_layout()
    plt.savefig(LCF_datapath + f"\\25\\{sample_id}.png",dpi=300)
    #plt.imsave(LCF_datapath + f"\\mask_setup\\{sample_id}_map_ni2.png", coeffs[0, :, :])
    # plt.imsave(LCF_datapath + f"\\initial_setup\\{sample_id}_map_ni3.png", coeffs[1, :, :])
    # plt.imsave(LCF_datapath + f"\\initial_setup\\{sample_id}_map_ni2-3.png", ni_ratio)