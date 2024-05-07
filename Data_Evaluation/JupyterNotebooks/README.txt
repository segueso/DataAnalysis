Etiquette for "Evaluation of Data"

Most of the analysis will be done using a Jupyter Notebook. 
Its streamless workflow is quite flexible and allows to repeat actions and 
itearate on them with minimal time.
To use them, we have to implement object-oriented classes and methods to 
import, evaluate, plot, fit and save the measured data.

Since the version control of .ipynb is hard, such files were added to the 
.gitignore file.
All finished analysis scipts will be exported as .py files and tracked using git.
To export a finised Notebook without the [Out ]: lines, we use the jupytext 
library, which can be easily installed using:
    `pip install jupytext`

The minimal export can be done in the console with:
    `jupytext --to py notebook.ipynb`

Or adding a percent comment where the cells end:
    `jupytext --to py:percent notebook.ipynb`

More info on this can be found here:
https://jupytext.readthedocs.io/en/latest/index.html