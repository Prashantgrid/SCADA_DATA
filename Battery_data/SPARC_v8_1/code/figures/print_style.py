"""Common Times-compatible TrueType text and math. Included with Matplotlib."""
import matplotlib as mpl
def style():
    mpl.rcParams.update({
        'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,
        'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'legend.fontsize':8.5,'axes.linewidth':.72,'axes.labelpad':2.5,
        'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
        'xtick.major.size':3.3,'ytick.major.size':3.3,
        'xtick.major.width':.65,'ytick.major.width':.65,
        'axes.grid':True,'grid.color':'#aaaaaa','grid.linestyle':':','grid.linewidth':.55,
        'axes.axisbelow':True,'legend.fancybox':False,'legend.edgecolor':'black',
        'legend.framealpha':1,'legend.borderpad':.29,'legend.handletextpad':.4,
        'pdf.fonttype':42,'ps.fonttype':42,'hatch.linewidth':.55})
