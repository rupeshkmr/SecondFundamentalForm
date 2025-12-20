#ifndef SECONDFUNDAMENTALFORMDISCRETIZATION_H
#define SECONDFUNDAMENTALFORMDISCRETIZATION_H

#include <Eigen/Core>
#include <Eigen/src/Core/util/Constants.h>
#include <vector>
#ifdef ARGUS_USE_FLOATS
using Real = float;
#else
using Real = double;
#endif
class MeshConnectivity;

class SecondFundamentalFormDiscretization
{
public:
	// Number of extra DOFs that the simulation needs to track per edge (angle, directors, etc)
	virtual int numExtraDOFs() const = 0;

	virtual void initializeExtraDOFs(Eigen::VectorXd& extraDOFs, const MeshConnectivity& mesh, const Eigen::MatrixXd& curPos) const = 0;

	/*
	 * Second fundamental form in the barycentric basis of face.
	 * Derivatives are with respect to vertices (0, 1, 2) of face, then vertices opposite (0, 1, 2), then the extra DOFs
	 */
	virtual Eigen::Matrix2d secondFundamentalForm(
	    const MeshConnectivity& mesh,
	    const Eigen::MatrixXd& curPos,
	    const Eigen::VectorXd& extraDOFs,
	    int face,
	    Eigen::MatrixXd* derivative,
	    std::vector<Eigen::MatrixXd>* hessian) const
	    = 0;
	virtual Eigen::Matrix2d secondFundamentalFormNew(
	    const MeshConnectivity& mesh,
	    const Eigen::Matrix<Real, 3, Eigen::Dynamic>& curPos,
	    const Eigen::VectorXd& extraDOFs,
	    int face,
	    Eigen::Matrix<Real, 4, 18>* derivative,
	    std::array<Eigen::Matrix<Real, 18, 18>, 4>* hessian) const
	    = 0;

	void testSecondFundamentalForm(const Eigen::MatrixXd& V, const Eigen::MatrixXi& F);
};

#endif
