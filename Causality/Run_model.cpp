#include "common_header.h"
#include "Run_model.h"
#include "npy_io.h"
#include <vector>
using namespace std;

void Print(vector<double>& a, char str[], int count_in_line)
{
	printf("%s:\n", str);
	if (a.size() == count_in_line){
		for (auto i = a.begin(); i != a.end(); i++)
			printf("%0.3e ", *i);
		printf("\n");
	} else if (a.size() == count_in_line*count_in_line) {
		int counter = 0;
		for (auto i = a.begin(); i != a.end(); i++) {
			printf("%0.3e ", *i);
			counter++;
			if (counter == count_in_line) {
				printf("\n");
				counter = 0;
			}
		}
		printf("\n");
	} else {
		printf("Error! Print()!\n");
		exit(0);
	}
}

double Find_Tmax(const string& fname, bool verbose)
{
	double s[2];
	ifstream file;
	if (is_npy_file(fname)) {
		vector<size_t> shape;
		file = load_npy_header<double>(fname, shape);
		std::cout << "Loaded array with shape: (";
		if (verbose) {
			for (size_t i = 0; i < shape.size(); ++i) {
				std::cout << shape[i];
				if (i < shape.size() - 1) std::cout << ", ";
			}
			std::cout << ")\n";
		}
		file.seekg(sizeof(double)*(shape[0]-1)*shape[1], ios::cur);
		file.read(reinterpret_cast<char*>(s), sizeof(double)*2);
	} else {	// dat file
		file.open(fname, ios::binary);
		while (!file.eof())
			file.read(reinterpret_cast<char*>(s), sizeof(double)*2);
	}
	file.close();
	if (verbose)
		printf("T_max=%0.3e\n", s[0]);
	return s[0];
}

// read data in [t0, t1)
void read_data(ifstream& file, double t0, double t1, double dt, 
	vector<vector<unsigned short int> >& X, int N)
{
	double s[2];
	int node_id, time_id;

	while (!file.eof())
	{
		file.read(reinterpret_cast<char*>(s), sizeof(double)*2);
		if (file.gcount() != sizeof(double)*2)
			break;
		if (s[0] >= t0 && s[0] < t1 && s[1] < N)
		{
			node_id = int(s[1]);
			time_id = int((s[0] - t0) / dt);
			X[node_id][time_id] = 1;
		}
		if (s[0] >= t1) {
			file.seekg(-sizeof(double)*2, ios::cur);
			break;
		}
	}
}

// y-->x  XX-Y- 101
void compute_p(
	vector<vector<unsigned short int> >& X, int y, int x, int N,
	vector<vector<double> >& z, int tau, int *order, int *m,
	int z_index)
{
	// Translate binary spike sequence to decimal represetation.
	int x_coding, y_coding;
	for (int i = order[2] - 1 + tau; i < X[0].size(); i++)
	{
		x_coding = X[x][i];
		y_coding = X[y][i - tau - 1];

		for (int j = 1; j < order[0] + 1; j++)
			x_coding = x_coding * 2 + X[x][i - j];
		for (int j = 1; j < order[1]; j++)
			y_coding = y_coding * 2 + X[y][i - tau - 1 - j];
		z[z_index][x_coding*m[1] + y_coding] += 1.0;
	}
}
