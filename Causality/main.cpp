/* TE based on IF model spike trains*/
//-----------------------------------------------------------------------------
//		Comments
//-----------------------------------------------------------------------------

#define _CRT_SECURE_NO_WARNINGS
#include <chrono>
#include <iomanip>
#include "common_header.h"
#include "npy_io.h"
int num_threads_openmp = 1;
#include "Compute_Causality.h"
#include "Run_model.h"
std::random_device rd;
std::mt19937 rng(rd());

// Tag identifying which mask a run used, embedded in the output filename.
// Two runs that differ only in --mask_file cover different neuron pairs, so they
// must not share an output file. Derived from the mask filename's basename with
// its extension dropped; '-' is remapped because it separates fields of the
// output filename (see causal4.Causality.mask_tag for the Python counterpart).
string make_mask_tag(const string &mask_file)
{
	string tag = mask_file;
	size_t slash = tag.find_last_of("/\\");
	if (slash != string::npos)
		tag = tag.substr(slash + 1);
	size_t dot = tag.find_last_of('.');
	if (dot != string::npos)
		tag = tag.substr(0, dot);
	for (size_t i = 0; i < tag.size(); i++)
		if (tag[i] == '-')
			tag[i] = '_';
	return tag;
}

int main(int argc, char **argv)
{
    bool verbose = false;
    bool shuffle_flag = false;
	bool auto_Tmax = false;
    // Config program options:
    po::options_description generic("Generic options");
    generic.add_options()
        ("help,h", "produce help message")
        ("verbose,v", po::bool_switch(&verbose), "show output")
        ("config,c", po::value<string>(), "config file (*.ini), relative to prefix")
        ;
    po::options_description data_structure(
		R"(Data structure of output file:
	The original data file contains N*N*(2*l+12+k) double-type values of
	pairwise inferenced causality values, which are organized as follows:
	For each pair of neurons (y,x), the following values are stored:
		TE value, idx of y, idx of x, p(x=1), p(y=1), p(x = 1 | x- = 0, y- = 0),
		\delta p_{y->x}: dp1,dp2,...,dpl,
		\Delta p_m = p(x = 1,y- = 1)/(p(x = 1)p(y- = 1)) - 1,
		te_order5, GC value, sum of TDMI over delays, sum of TDCC^2 over delays,
		appxo for 2sumDMI,
		\delta p_{x->x}: dpx1,dpx2,...,dpxk (p(x = 1 | x-[k-i] = 1, y- = 0) - p(x = 1 | x- = 0, y- = 0)),
		\delta p_{x1->x}: dpxy1,dpxy2,...,dpxyl (p(x = 1 | x-[k-1] = 1, y-[l-i] = 1) - p(x = 1 | x-[k-1] = 1, y- = 0)).)"
	);
    po::options_description config("Configs");
    config.add_options()
        ("spike_train_filename,f", po::value<string>(), "str, filename of spike train data file")
        ("N,N", po::value<int>()->default_value(2), "int, number of neurons")
        ("order", po::value<string>()->default_value("1 1"), "tuple, order of TE. Syntax: 'order_x order_y', 'k l'; ")
        ("Tmax,T", po::value<double>()->default_value(1e7), "float, maximum time length used in estimation, default unit in ms.")
        ("DT", po::value<double>()->default_value(1e5), "float, minimum length of time series, same unit as Tmax.")
        ("auto_Tmax", po::bool_switch(&auto_Tmax), "bool, auto-adjust Tmax to the maximum time of the spike train data.")
        ("dt", po::value<double>()->default_value(0.5), "float, temporal binsize to binarize spike trains, same unit as Tmax.")
        ("delay", po::value<double>()->default_value(0.0), "float, time delay, tau, same unit as Tmax.")
        ("shuffle,s", po::bool_switch(&shuffle_flag), "bool, shuffle the raw spike train for permutation test.")
        ("path,p", po::value<string>()->default_value("./"), "str, path for spike train, masking and output files")
        ("n_thread,j", po::value<int>()->default_value(1), "int, number of threads for causality estimation")
        ("mask_file", po::value<string>(), "str, filename of mask file in compressed sparse matrix.")
        ;
    // create variable map
    po::variables_map vm;
    po::options_description cml_options;
    cml_options.add(generic).add(config);
    po::store(po::parse_command_line(argc, argv, cml_options), vm);
    po::notify(vm);
    if (vm.count("help")) {
        cout << generic << '\n';
        cout << data_structure << '\n';
        cout << config << '\n';
        return 1;
    }
    // loading parsers from config file
    ifstream config_file;
    if (vm.count("config")) {
        string cfname = vm["config"].as<string>();
        config_file.open(cfname.c_str());
        if (!config_file) {
            cout << "[WARNNING]: config file '" << cfname << "' does not exist! Run with default configs and CML arguments" << endl;
        } else {
            po::store(po::parse_config_file(config_file, config), vm);
            po::notify(vm);
        }
    }
    // Override config params with cml params
    po::store(po::parse_command_line(argc, argv, cml_options), vm);
    po::notify(vm);

    // define variables
    num_threads_openmp = vm["n_thread"].as<int>();


    // --------------------------------------
    int N = vm["N"].as<int>();				// total neuron number
	double Tmax = vm["Tmax"].as<double>();	// total Tmax
	double DT = vm["DT"].as<double>();		// division into DT length
	double dt = vm["dt"].as<double>();		// temporal binsize
    int order[3];			// order x , order y , max order +1
    int k;					// k = order_y
	double delay = vm["delay"].as<double>();	
		// delay: x(t+delay+dt), x(t+delay), y(t)
    int tau = int(delay / dt);
		// tau = delay/dt,  delay: x(n+tau+1), x(n+tau), y(n)
    double L, accuracy[4], threshold[4];

    int m[2];		// pow(2.0,order_x) and pow(2,order_y)

    vector<int> order_vec;
	str2vec(vm["order"].as<string>(), order_vec);
	for (int i = 0; i < 2; i++)
		order[i] = order_vec[i];

    string input_filename = vm["spike_train_filename"].as<string>();
	// naming output folder 
	string path = vm["path"].as<string>() + '/';

    // Output_filename();
	k = order[1];
	m[0] = int(pow(2.0, order[0]));
	m[1] = int(pow(2.0, order[1]));
	order[2] = order[0] > order[1] ? order[0] : order[1];
	order[2]++;

    // Run_model();
    int read_repeat, data_length, interval;

	auto ct0 = chrono::steady_clock::now();
	clock_t t0 = clock();

	string fp_str = path + input_filename + "_spike_train";
	ifstream file;
	file.open(fp_str + ".npy", ios::binary);
	if (file.is_open()) {
		if (verbose)
			cout << "read file: " << fp_str << ".npy" << endl;
		fp_str += ".npy";
		file.close();
	} else {
		if (verbose) {
			cout << "Error in read file: " << fp_str << ".npy" << endl;
			cout << "try to read file: " << fp_str << ".dat ..." << endl;
		}
		file.open(fp_str + ".dat", ios::binary);
		if (file.is_open()) {
			if (verbose)
				cout << "read file: " << fp_str << ".dat" << endl;
			fp_str += ".dat";
			file.close();
		} else {
			cout << "Error in read file: " << fp_str << ".dat" << endl;
			throw std::runtime_error("Failed to open *.npy or *.dat file.");
		}
	}

	if (auto_Tmax) {
		if (verbose)
			cout << "automatically detect Tmax: ";
		Tmax = Find_Tmax(fp_str, verbose); // find the data time Tmax
	}

	// DT is the streaming chunk size (data_length = DT/dt), not a floor on how
	// much data to analyse. When less than one chunk is requested, shrink the
	// chunk to fit rather than raising Tmax to DT: doing the latter silently
	// analysed more data than was asked for, and stamped the output filename
	// with a T= no caller had requested, so the estimation could not be found
	// again afterwards.
	if (Tmax > 0 && Tmax / DT <= 0.99)
	{
		if (verbose)
			printf("Tmax=%0.3e < DT=%0.3e, reducing DT to Tmax.\n", Tmax, DT);
		DT = Tmax;
	}
	read_repeat = int(Tmax / DT + 0.01);

	// compute the probability distribution	
	// most memory cost
	data_length = int(DT / dt);

	string mask_fname;
	bool mask_toggle = false;
	vector<vector<double> > mask_indices(2);
    if (vm.count("mask_file")) {
		mask_fname = path + vm["mask_file"].as<string>();
		if (is_npy_file(mask_fname)) {
			std::string dtype_str = check_npy_dtype(mask_fname);
			vector<size_t> shape;
			if (dtype_str == "<f8") {
				vector<double> tmp = load_npy<double>(mask_fname, shape);
				for (int i = 0; i < 2; i++)
					mask_indices[i] = vector<double>(tmp.begin() + i * shape[1], tmp.begin() + (i + 1) * shape[1]);
			} else if (dtype_str == "<f4") {
				vector<float> tmp = load_npy<float>(mask_fname, shape);
				for (int i = 0; i < 2; i++)
					mask_indices[i] = vector<double>(tmp.begin() + i * shape[1], tmp.begin() + (i + 1) * shape[1]);
			} else if (dtype_str == "<i8") {
				vector<int64_t> tmp = load_npy<int64_t>(mask_fname, shape);
				for (int i = 0; i < 2; i++)
					mask_indices[i] = vector<double>(tmp.begin() + i * shape[1], tmp.begin() + (i + 1) * shape[1]);
			} else if (dtype_str == "<i4") {
				vector<int32_t> tmp = load_npy<int32_t>(mask_fname, shape);
				for (int i = 0; i < 2; i++)
					mask_indices[i] = vector<double>(tmp.begin() + i * shape[1], tmp.begin() + (i + 1) * shape[1]);
			} else
				throw std::runtime_error("Unsupported dtype in mask file: " + dtype_str);
			mask_toggle = true;
			if (verbose)
				cout << "mask on, and mask_size=" << shape[1] << endl;
		} else {
			ifstream fp_mask(mask_fname, ios::binary);
			if (!fp_mask.is_open())
				cout << "Warning! can not open connect matrix file! " << mask_fname << endl;
			else {
				if (verbose)
					cout << "mask file: " << mask_fname << endl;
				long int file_size;
				double s;
				fp_mask.seekg(0, ios::end);
				file_size = fp_mask.tellg()/sizeof(double);
				fp_mask.seekg(0, ios::beg);

				for (int i = 0; i < 2; i++) {
					mask_indices[i].resize(file_size/2, 0);
					fp_mask.read(reinterpret_cast<char*>(mask_indices[i].data()), sizeof(double)*file_size/2);
				}
				fp_mask.close();
				mask_toggle = true;
				if (verbose)
					cout << "mask on, and mask_size=" << mask_indices[0].size() << endl;
			}
		}

	}

    // X[id][0/1]  | size=(N, DT/dt+1) | partial binarized spike train
	vector<vector<unsigned short int> > X(N, vector<unsigned short int>(data_length, 0));

    // z[i-->j][p] | size=(N*N, 2**(1+order[0]+order[1]) | pair wise TE's p(x,x-,y-)
	vector<vector<double> > z;
	if (mask_toggle)
		z.resize(mask_indices[0].size(), vector<double>(2 * m[0] * m[1], 0));
	else
		z.resize(N*N, vector<double>(2 * m[0] * m[1], 0));

	if (is_npy_file(fp_str)) {
		vector<size_t> shape;
		file = load_npy_header(fp_str, shape);
	} else {
		file.open(fp_str, ios::binary);
	}
	int num_pairs = mask_toggle ? mask_indices[0].size() : N * N;
	for (int id = 0; id < read_repeat; id++)
	{
		read_data(file, 1.0*id*data_length*dt, 1.0*(1 + id)*data_length*dt, dt, X, N);
		//Notice!  id*data_length may larger than MAX INT 2147483647

		// shuffling data
		if (shuffle_flag) {
			for (int neu_id=0; neu_id < N; neu_id ++)
				shuffle(&X[neu_id][0], &X[neu_id][data_length], rng);
		}

		#pragma omp parallel for num_threads(num_threads_openmp)
		for (int i = 0; i < num_pairs; i++) {  // y-->x
			int x, y;
			if (mask_toggle)	// y: pre, x: post
				y = mask_indices[0][i], x = mask_indices[1][i];
			else
				y = i / N, x = i % N;
			// Comment below the calculate auto-correlation
			if (y == x)
				continue;
			compute_p(X, y, x, N, z, tau, order, m, i);
		}
		#pragma omp parallel for num_threads(num_threads_openmp)
		for (int i = 0; i < N; i++)
			X[i].assign(data_length, 0);
	}
	file.close();

	// Count the number of total events
	L = 0;
	size_t id_nonzero = 0;
	for (int i = 0; i < num_pairs; i++) {  // y-->x
		int x, y;
		if (mask_toggle)	// y: pre, x: post
			y = mask_indices[0][i], x = mask_indices[1][i];
		else
			y = i / N, x = i % N;
		if (x != y) {
			id_nonzero = i;
			break;
		}
	}
	for (int i = 0; i < 2 * m[0] * m[1]; i++)
		L += z[id_nonzero][i];

	for (auto i = z.begin(); i != z.end(); i++)
		for (auto j = (*i).begin(); j != (*i).end(); j++)
			*j /= L;

	auto ct1 = chrono::steady_clock::now();
	clock_t t1 = clock();
	// compute TE(x_n+1+tau,x_n+tau,y_n), GC(x_n+1+tau,x_n+tau,y_n) 
	// sum DMI(x_n+1+tau,y_n), CC(x_n+1+tau,y_n)

	// Format output filename using std::ostringstream with controlled precision
    ostringstream oss;
    oss << path << "causality_data/";
    oss << "TGIC2.0-K=" << order[0] << "_" << order[1]
        << "bin=" << fixed << setprecision(2) << dt
        << "delay=" << fixed << setprecision(2) << delay
        << "T=" << scientific << setprecision(2) << Tmax;
    // Only tag when masking actually took effect: an unreadable mask file falls
    // through to a full N*N estimation, which must not pose as a masked result.
    if (mask_toggle)
        oss << "mask=" << make_mask_tag(vm["mask_file"].as<string>());
    oss << "-";
    oss << input_filename;
    if (shuffle_flag)
        oss << "_shuffle";
    oss << ".npy";
    string output_filename = oss.str();

	ofstream ofile = save_npy_header<double>(
		output_filename, {(size_t)num_pairs, (size_t)(2 * order[1] + 12 + order[0])});

	if (verbose)
		cout << "save to file :" << output_filename << endl << endl;

    // TE, GC, sum of DMI, sum of NCC^2 y-->x	
	compute_causality(z, order, m, N, ofile, mask_toggle, mask_indices);

	ofile.close();

	auto ct2 = chrono::steady_clock::now();
	clock_t t2 = clock();
	if (verbose) {
		std::chrono::duration<double> elapsed_seconds;
		printf("Tmax=%0.2e L=%0.2e\n\n", Tmax, L);
        elapsed_seconds = ct1 - ct0;
		printf(">> preprocessing time: %0.3f s (CPU time: %0.3f s)\n", elapsed_seconds, double(t1 - t0) / CLOCKS_PER_SEC);
        elapsed_seconds = ct2 - ct1;
		printf(">> estimation time:    %0.3f s (CPU time: %0.3f s)\n", elapsed_seconds, double(t2 - t1) / CLOCKS_PER_SEC);
        elapsed_seconds = ct2 - ct0;
		printf(">> total time:         %0.3f s (CPU time: %0.3f s)\n", elapsed_seconds, double(t2 - t0) / CLOCKS_PER_SEC);
    }

    return 0;
}