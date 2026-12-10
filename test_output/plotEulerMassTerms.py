import numpy as np
import warnings
import swiftsimio as sw # type: ignore
import matplotlib.pyplot as plt
import unyt
import argparse

warnings.filterwarnings(action="ignore", category=RuntimeWarning)

#==========================
# Define clumpsy functions 
#==========================
def load_euler_mass_terms(file, mass_term):
    data = sw.load(file)

    if mass_term == "thermal":
        euler_term = data.spherical_overdensity_200_crit.euler_mass_thermal_support
    elif mass_term == "turbulence" or mass_term == "turbulent":
        euler_term = data.spherical_overdensity_200_crit.euler_mass_turbulent_support
    elif mass_term == "rotational":
        euler_term = data.spherical_overdensity_200_crit.euler_mass_rotational_support
    elif mass_term == "streaming":
        euler_term = data.spherical_overdensity_200_crit.euler_mass_streaming_support
    else:
        raise RuntimeError(
            f"Selected mass term ({mass_term}) is not accepted; "
            f"available options are: thermal, tubulence (or turbulent), rotational, streaming."
        )
    log_mass_total = np.log10(data.spherical_overdensity_200_crit.total_mass.to(unyt.Msun))
    SOradius = data.spherical_overdensity_200_crit.soradius.to(unyt.Mpc)

    return euler_term, log_mass_total, SOradius

def create_labels(ax, radial_bins, angular_bins):
    ax.set_ylim(-0.3, 1.3)
    ax.tick_params(axis='both', which='both', right=True, top=True, labelleft=True, labelbottom=True, direction="in")
    ax.axhline(y=1, c='black', ls=':', zorder=-1)
    ax.axhline(y=0, c='black', ls=':', zorder=-1)
    label = rf'S_\mathrm{{{selected_mass_term}}}'
    ax.set_ylabel(rf"${label}$")

    if selected_mass_term == "streaming":
        ax.xaxis.set_ticks(
            [0.01, 0.1, 1],
            ["0.01", "0.1", "1"]
        )
        ax.set_xlabel(r"$r\ [R_\mathrm{200c}]$")
        ax.text(
            x=0.01, 
            y=1.05, 
            s=f"Radial bins: {radial_bins}\nAngular bins: {angular_bins}"
        )
        ax.legend(
            frameon=False
        )

    else:
        plt.setp(ax.get_xticklabels(), visible=False)
    return None

#=================
# Parse arguments
#=================
argparser = argparse.ArgumentParser()
argparser.add_argument("simname", help="Provide name of simulation, e.g. L100m7")
argparser.add_argument("snapnum", help="Provide snapshot number of simulation, e.g. 127 for z=0")
argparser.add_argument("num_radial_bins", help="Provide number of radial bins, e.g. 20")
argparser.add_argument("num_angular_bins", help="Provide number of angular bins, e.g. 48")
argparser.add_argument(
    "plot_shaded_areas", 
    help="Choose to plot 25th to 75th percentiles, use 0 for False and 1 for True",
)

args = argparser.parse_args()

simname = args.simname
snapnum = args.snapnum.zfill(4)
num_radial_bins = int(args.num_radial_bins)
num_angular_bins = int(args.num_angular_bins)
plot_shaded_regions = bool(int(args.plot_shaded_areas))

base_name = "convergence" + "/" + "halo_properties" + "_" + simname + "_" + snapnum

#===============
# Set up figure
#===============
fig = plt.figure(figsize=(5, 12))
gs = fig.add_gridspec(
    nrows=4,
    ncols=1,
    hspace=0.0,
)

# Add figure axes
axes = [
    fig.add_subplot(gs[i]) 
    for i in range(4) 
]

mass_terms = ["thermal", "turbulent", "rotational", "streaming"]

inner_radius, outer_radius = 0.01, 1.2

mass_bins = [
    (11.9, 12.1),  # MW-mass halos
    (12.9, 13.1),  # group-mass halos
    (13.5, 14.5)   # cluster-mass halos
]

# Initialize plotting labsels and colors
colors = [
    (1.0, 0.0, 1.0),
    (0.1, 0.9, 0.9),
    (0.95, 0.7, 0.0)
]
dark_factor = 0.6
dark = [
    tuple(dark_factor * x for x in (1.0, 0.0, 1.0)), 
    tuple(dark_factor * x for x in (0.1, 0.9, 0.9)),
    tuple(dark_factor * x for x in (0.95, 0.7, 0.0))
]

# Create the radial bins
multiplicative_factor = (outer_radius / inner_radius)**(1.0 / num_radial_bins)
bin_edges = inner_radius * multiplicative_factor**np.arange(num_radial_bins + 1)
bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])

file = base_name + "_" + str(num_radial_bins) + "_" + str(num_angular_bins) + ".hdf5"

for selected_mass_term, ax in zip(mass_terms, axes):
    euler_mass_term, log_mass_total, SOradius = load_euler_mass_terms(file, selected_mass_term)

    MW_mask = (11.9 <= log_mass_total) & (log_mass_total < 12.1)
    group_mask = (12.9 <= log_mass_total) & (log_mass_total < 13.1)
    cluster_mask = (13.5 <= log_mass_total) & (log_mass_total < 14.5)

    # Now we loop over the three object types (MWs, groups and clusters)
    # and plot the resulting median Euler mass terms for each type
    for k, (mask, mass_bin) in enumerate(zip([MW_mask, group_mask, cluster_mask], mass_bins)):

        if mask.sum() == 0:
            print(f"No halos found in mass bin {mass_bin}, skipping...")
            continue
    
        median_euler_mass_term = np.nanmedian(euler_mass_term[mask], axis=0)

        ax.semilogx(bin_centers, median_euler_mass_term, lw=2.5, c=dark[k], ls="-")
        ax.semilogx(
            bin_centers, median_euler_mass_term, lw=2, c=colors[k], ls="-", 
            label=rf"${mass_bin[0]} \leq \log_{{10}}(M/\mathrm{{M_\odot}}) < {mass_bin[1]}$"
        )

        if plot_shaded_regions:
            ax.fill_between(
                bin_centers,
                np.percentile(euler_mass_term[mask], 25, axis=0),
                np.percentile(euler_mass_term[mask], 75, axis=0),
                color=colors[k],
                alpha=0.3
            )

    create_labels(ax, num_radial_bins, num_angular_bins)

# plt.title(f"{selected_mass_term.capitalize()} support for MW- (purple), group- (blue) and cluster-mass (orange) halos")

plt.savefig(
    f'convergence/All_terms_{simname}_{snapnum}_{num_radial_bins}_{num_angular_bins}.png',
    bbox_inches='tight',
    dpi=300
)
plt.close()