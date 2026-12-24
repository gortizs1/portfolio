#----------------------------------------------------------------------------------------------------#
# FILE: projectc.py									#
# PURPOSE: Analyze eddy flux data from Harvard Forest						#
#												#
#----------------------------------------------------------------------------------------------------#


#----------#
# Notes:   #
#----------#


#----------------------#
# Required libraries   #
#----------------------#

import numpy as np
import matplotlib.pyplot as plt


#---------------------------#
# FUNCTION: readdata        #
#---------------------------#

def readdata(filename):
    """
    Read the Harvard Forest CSV file into a NumPy array.

    Parameters
    ----------
    filename : str
        Path to the CSV data file.

    Returns
    -------
    data : ndarray
        2D array containing all columns from the file.
 
    """
    # Purpose: Read in Harvard Forest data 
    data = np.genfromtxt(filename, delimiter=",", skip_header=1)
    return data


#---------------------------#
# FUNCTION: summarizedata   #
#---------------------------#

def summarizedata(hf):
    """
    Plot the CO2 flux time series and calculate basic summary statistics.

    Parameters
    ----------
    hf : ndarray
        Harvard Forest dataset.

    Returns
    -------
    list
        Number of observations, mean, 25th quantile, and 75th quantile.

    """
    # Purpose:
    #	Create a plot of the CO2 data as a time series
    #	Calculate several summary statistics about the dataset.
    
    # Read in data from the Harvard Forest
    flux = hf[:,3]
    year = hf[:, 0]
    doy = hf[:, 2]
    
    #create an array of boleans where true is leap year
    is_leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    
    #creates an array with the days in a year based on the is_leap array
    days_in_year = np.where(is_leap, 366, 365)

    frac_year = year + doy / days_in_year
    
    # Create a time series plot of the data
    plt.figure()
    plt.scatter(frac_year, flux)
    plt.title("CO2 flux data as a time series")
    plt.ylabel("CO2 flux")
    plt.xlabel("Date")
        
    # Display the plot
    #plt.show()

    # Find the number of data points
    n_pnt = np.round(len(flux), 3)
    
    # Find the mean of the data
    mean = np.round(np.mean(flux), 3)
    
    # Find the 25th percentile of the data points
    q25 = np.round(np.quantile(flux, 0.25), 3)
    
    # Find the 75th percentile of the data points
    q75 = np.round(np.quantile(flux, 0.75), 3)
    
    # Return the number of data points, the mean, the 25th percentile, and the 75th percentile
    return [n_pnt, mean, q25, q75]


#---------------------------#
# FUNCTION: missingdata     #
#---------------------------#

def missingdata(hf):
    """
    Calculate and plot the percentage of missing daily measurements per year.

    Parameters
    ----------
    hf : ndarray
        Harvard Forest dataset.

    Returns
    -------
    missing_list : list
        Percentage of missing days for each year in the record.

    """
    # Purpose: 
    # 	Find the percentage of missing data points in each year
    
    # Read in the data from the Harvard Forest
    years = hf[:,0]
    year_list = []
    missing_list = []
    
    
    # Find the percentage of data in each year that are missing
    for year in range(int(np.min(years)), int(np.max(years+1))):
        year_list.append(year)
        #Checking to see if it is a leap year and assigning the amount of days
        is_leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
        days = 366 if is_leap else 365
        
        data_points = np.count_nonzero(years==year)
        missing_data = np.round(100*(days-data_points)/days, 3)
        missing_list.append(missing_data)
    
    
    # Create a bar plot showing the percentage of data that are
    # missing in each year
    plt.figure(figsize=(9,5))
    plt.bar(year_list, missing_list)
    plt.title("Percent of missing data per year")
    plt.xlabel("Year")
    plt.ylabel("% Missing data")
    plt.xticks(year_list, rotation="vertical")
        
    # Display the plot
    #plt.show()
    
    # Return the result
    return missing_list



#---------------------------#
# FUNCTION: seasonalcycle   #
#---------------------------#

def seasonalcycle(hf):
    """
    Calculate monthly mean CO2 fluxes by year and plot 1995 through 2000.

    Parameters
    ----------
    hf : ndarray
        Harvard Forest dataset.

    Returns
    -------
    data_array : ndarray
        2D array (years x 12 months) of average monthly CO2 fluxes.

    """
    # Purpose: 
    # 	Find the average flux by month for each year
    #	Plot the average monthly flux for years 1995 through (and including) 2000.
    
    # Read in the data from the Harvard Forest
    years = hf[:,0]
    months = hf[:,1]
    flux = hf[:,3]
    
    # Determine the range of years
    year_range = range(int(np.min(years)), int(np.max(years+1)))
    
    # Find the average CO2 flux in each month
    data_array = np.full((len(year_range), 12), np.nan)
    
    for i, year in enumerate(year_range):
        for month in range(1,13):
            data = flux[(months==month) & (years==year)]
            average = np.mean(data) if len(data) > 0 else np.nan
            data_array[i, month-1] = average
    
                       
                        
    # Plot the average fluxes by month in several different years
    plt.figure()
    plt.title("Seasonal patterns")
    plt.xlabel("Month")
    plt.ylabel("Average CO2")
    
    for i in range(1995, 2001):
        if i in year_range:
            plt.plot(np.arange(1,13), data_array[i-int(np.min(years)),:], label=str(i))
   
    plt.legend()
    # Display the plot
    #plt.show()
    
    # Return the result
    return data_array


#---------------------------#
# FUNCTION: HFregression    #
#---------------------------#

class HFregression:
    """Linear regression model for predicting CO2 flux from environmental variables."""
    
    def __init__(self, X, z, times):
        
        """
        Store predictor matrix, target flux vector, and fractional year timestamps.

        Parameters
        ----------
        X : ndarray
            Predictor matrix including intercept column.
        z : ndarray
            Observed CO2 flux values.
        times : ndarray
            Fractional years corresponding to each observation.
        """
        
        self.X=X
        self.z=z
        self.times=times
        self.beta = None

    def fit(self):
       """ Estimate regression coefficients"""
       beta = np.linalg.inv((self.X).T @ self.X) @ (self.X).T @ self.z
        # Store coefficients as an instance variable
       self.beta = beta

    def predict(self):
        """
        Calculate modeled CO2 fluxes.

        Returns
        -------
        ndarray
            Predicted CO2 flux values.
        """
        self.prediction = self.X @ self.beta
        return self.prediction

    def correlation(self):
        """
        Calculate the correlation coefficient between observed and modeled flux.

        Returns
        -------
        float
            Correlation coefficient rounded to two decimal places.
        """
       
        r = np.corrcoef(self.z, self.prediction)[0, 1]
        return np.round(r,2)
	

    def plot(self):
        """Plot observed vs. modeled flux and individual predictor contributions."""
        
        fig, ax = plt.subplots(2, 1, figsize=(8,6))
        ax[0].set_title("Time series of model fit")
        ax[0].set_ylabel("CO2 Flux")
        ax[0].set_xlabel("Date")
        ax[0].plot(self.times, self.z, label="Data")
        ax[0].plot(self.times, self.prediction, label="Model")
        ax[0].legend(loc="lower left")
        ax[0].text(1995, 15, f"r = {self.correlation()}")
        X_cont = self.X*self.beta
        
        ax[1].set_title("Contribution of different model components")
        ax[1].set_ylabel("CO2 Flux")
        ax[1].set_xlabel("Date")
        ax[1].plot(self.times, X_cont[:,0], label="Intercept", color="forestgreen")
        ax[1].plot(self.times, X_cont[:,1], label="Net radiation", color="crimson")
        ax[1].plot(self.times, X_cont[:,2], label="Air temperature", color="darkorange")
        ax[1].plot(self.times, X_cont[:,3], label="Water vapor", color="royalblue")
        ax[1].plot(self.times, X_cont[:,4], label="Wind speed", color="rebeccapurple")
        ax[1].legend(loc="lower left")
        
        plt.tight_layout()
        #plt.show()
	


#----------------------------#
# FUNCTION: averagecarbon    #
#----------------------------#

def averagecarbon(hf, modelest):
    """
    Calculate and plot the annual average modeled CO2 flux.

    Parameters
    ----------
    hf : ndarray
        Harvard Forest dataset.
    modelest : ndarray
        Modeled CO2 flux predictions.

    Returns
    -------
    average_list : list
        Mean modeled CO2 flux for each year in the record.
    """
    # PURPOSE: calculate the average carbon flux from the 
    # model for each year of the simulations. Create a time series plot
    # showing the carbon flux by year.
    
    # Read in the data from the Harvard Forest
    years = hf[:,0]
    year_range = range(int(np.min(years)), int(np.max(years+1)))
    
    # Calculate the average, modeled CO2 flux for each year
    average_list = []
    for year in year_range:
        mask = modelest[hf[:, 0] == year]
        average = np.round(np.mean(mask), 3) if len(mask) > 0 else np.nan
        average_list.append(average)        
    
    # Create a plot of points showing the average modeled CO2 flux for each year
    plt.figure()
    plt.title("Average CO2 flux per year")
    plt.ylabel("CO2 Flux")
    plt.xlabel("Year")
    plt.scatter(year_range, average_list)
    plt.axhline(0, color="k")
    # Display the plot
    #plt.show()
    
    # Return the result
    return average_list


#-----------------------------------------#
# Execute the functions defined above     #
#-----------------------------------------#

if __name__ == "__main__": 
    filename              = 'harvard_forest.csv'
    hf                    = readdata(filename)
    ndata,hfmean,hf25,hf75= summarizedata(hf)
    missing_data          = missingdata(hf)
    month_means           = seasonalcycle(hf)
    X = np.column_stack((np.ones((len(hf),1)), hf[:,4:]))
    z = hf[:,3]
    
    #create an array of boleans where true is leap year
    is_leap = (hf[:,0] % 4 == 0) & ((hf[:,0] % 100 != 0) | (hf[:,0] % 400 == 0))
    #creates an array with the days in a year based on the is_leap array
    days_in_year = np.where(is_leap, 366, 365)
    times = hf[:,0] + hf[:, 2] / days_in_year
    
    hf_reg                = HFregression(X,z,times)
    hf_reg.fit()
    prediction		  = hf_reg.predict()
    r_value 		  = hf_reg.correlation()
    hf_reg.plot()
    means                 = averagecarbon(hf, prediction) 

#-----------------------------------------------------------------------------------------------#
# END OF SCRIPT
#-----------------------------------------------------------------------------------------------#
